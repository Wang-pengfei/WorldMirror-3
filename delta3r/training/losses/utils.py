from math import ceil, floor
import os

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from wm_common.data.depth_normals import Depth2Normal, point_map_to_normal, robust_normal_from_xyz

def check_and_fix_inf_nan(loss_tensor, loss_name, hard_max = 100, label = ""):
    """
    Checks if 'loss_tensor' contains inf or nan. If it does, replace those
    values with zero and print the name of the loss tensor.

    Args:
        loss_tensor (torch.Tensor): The loss tensor to check.
        loss_name (str): Name of the loss (for diagnostic prints).

    Returns:
        torch.Tensor: The checked and fixed loss tensor, with inf/nan replaced by 0.
    """

    # Keep sanitization on-device in the normal training path. Converting the
    # result of ``any()`` to a Python bool synchronizes the CUDA stream, and
    # this helper is called several times by every active dense loss. Detailed
    # prints remain available as an opt-in diagnostic.
    diagnose = os.environ.get("HYWM_LOG_NONFINITE_LOSS", "0").lower() in (
        "1", "true", "yes", "on",
    )
    if diagnose:
        nonfinite = ~torch.isfinite(loss_tensor)
        if nonfinite.any():
            for _ in range(10):
                print(
                    f"{label}, {loss_name} has inf or nan. "
                    "Setting those values to 0."
                )
    loss_tensor = torch.nan_to_num(
        loss_tensor, nan=0.0, posinf=0.0, neginf=0.0
    )
    if hard_max is not None:
        loss_tensor = torch.clamp(loss_tensor, min=-hard_max, max=hard_max)

    return loss_tensor


# regression loss with wrapper
def regression_loss(pred, gt, mask, conf=None, gradient_loss_fn=None, gamma=1.0, alpha=0.2, valid_range=-1, loss_name='depth', loss_type='L2', intrinsics=None, gt_depth=None):
    """
    Core regression loss function with confidence weighting and optional gradient loss.

    Computes:
    1. gamma * ||pred - gt||^2 * conf - alpha * log(conf)
    2. Optional gradient loss

    Args:
        pred: (B, S, H, W, C) predicted values
        gt: (B, S, H, W, C) ground truth values
        mask: (B, S, H, W) valid pixel mask
        conf: (B, S, H, W) confidence weights (optional)
        gradient_loss_fn: Type of gradient loss ("normal", "grad", etc.)
        gamma: Weight for confidence loss
        alpha: Weight for confidence regularization
        valid_range: Quantile range for outlier filtering
        intrinsics: (B, S, 3, 3) camera intrinsics
        gt_depth: (B, S, H, W) ground truth depth for depth-regularized loss.
                  When provided, loss_reg and loss_conf are divided by gt_depth per pixel,
                  so that far-away points contribute less to the loss.

    Returns:
        loss_conf: Confidence-weighted loss
        loss_grad: Gradient loss (0 if not specified)
        loss_reg: Regular L2 loss
    """
    bb, ss, hh, ww, nc = pred.shape

    # Compute L2 distance between predicted and ground truth points
    if loss_type == 'L2':
        loss_reg = torch.norm(gt[mask] - pred[mask], dim=-1)
    elif loss_type == 'L1':
        loss_reg = torch.abs(gt[mask] - pred[mask]).sum(dim=-1)

    loss_reg = check_and_fix_inf_nan(loss_reg, f"loss_reg_{loss_name}")

    # Depth regularization: divide per-pixel loss by gt depth so that
    # far-away points (larger depth) contribute proportionally less.
    if gt_depth is not None:
        depth_weight = gt_depth[mask].clamp(min=1e-3)  # (N,) avoid division by zero
        loss_reg = loss_reg / depth_weight
        loss_reg = check_and_fix_inf_nan(loss_reg, f"loss_reg_{loss_name}_depth_reg")

    # Confidence-weighted loss: gamma * loss * conf - alpha * log(conf)
    # This encourages the model to be confident on easy examples and less confident on hard ones
    if conf is not None:
        loss_conf = gamma * loss_reg * conf[mask] - alpha * torch.log(conf[mask])
        loss_conf = check_and_fix_inf_nan(loss_conf, f"loss_conf_{loss_name}")
    else:
        loss_conf = 0 * loss_reg

    # Initialize gradient loss as tensor
    loss_grad = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)

    # Prepare confidence for gradient loss if needed
    if gradient_loss_fn is not None and "conf" in gradient_loss_fn:
        to_feed_conf = conf.reshape(bb*ss, hh, ww)
    else:
        to_feed_conf = None

    # Compute gradient loss if specified for spatial smoothness
    if gradient_loss_fn is not None and "normal" in gradient_loss_fn and "grad" not in gradient_loss_fn:
        # Surface normal-based gradient loss
        loss_grad = gradient_loss_multi_scale_wrapper(
            pred.reshape(bb*ss, hh, ww, nc),
            gt.reshape(bb*ss, hh, ww, nc),
            mask.reshape(bb*ss, hh, ww),
            gradient_loss_fn=normal_loss,
            scales=3,
            conf=to_feed_conf,
            intrinsics=intrinsics.reshape(bb*ss, 3, 3) if intrinsics is not None else None
        )
    elif gradient_loss_fn is not None and "grad" in gradient_loss_fn and "normal" not in gradient_loss_fn:
        # Standard gradient-based loss
        loss_grad = gradient_loss_multi_scale_wrapper(
            pred.reshape(bb*ss, hh, ww, nc),
            gt.reshape(bb*ss, hh, ww, nc),
            mask.reshape(bb*ss, hh, ww),
            gradient_loss_fn=gradient_loss,
            conf=to_feed_conf,
        )
    elif gradient_loss_fn is not None and "normal+grad" in gradient_loss_fn:
        print(f"Using normal+grad loss for {loss_name}")
        # Surface normal-based gradient loss
        loss_normal = gradient_loss_multi_scale_wrapper(
            pred.reshape(bb*ss, hh, ww, nc),
            gt.reshape(bb*ss, hh, ww, nc),
            mask.reshape(bb*ss, hh, ww),
            gradient_loss_fn=normal_loss,
            scales=3,
            conf=to_feed_conf,
            intrinsics=intrinsics.reshape(bb*ss, 3, 3) if intrinsics is not None else None
        )
        # Standard gradient-based loss
        loss_grad = gradient_loss_multi_scale_wrapper(
            pred.reshape(bb*ss, hh, ww, nc),
            gt.reshape(bb*ss, hh, ww, nc),
            mask.reshape(bb*ss, hh, ww),
            gradient_loss_fn=gradient_loss,
            conf=to_feed_conf,
        )
        loss_grad = loss_normal * 0.3 + loss_grad

    # Process confidence-weighted loss
    if loss_conf.numel() > 0:
        # Filter out outliers using quantile-based thresholding
        if valid_range>0:
            loss_conf = quantile_filtered_mean(loss_conf, valid_range)
        else:
            loss_conf = check_and_fix_inf_nan(
                loss_conf, f"loss_conf_{loss_name}"
            ).mean()
    else:
        loss_conf = (0.0 * pred).mean()

    # Process regular regression loss
    if loss_reg.numel() > 0:
        # Filter out outliers using quantile-based thresholding
        if valid_range>0:
            loss_reg = quantile_filtered_mean(loss_reg, valid_range)
        else:
            loss_reg = check_and_fix_inf_nan(
                loss_reg, f"loss_reg_{loss_name}"
            ).mean()
    else:
        loss_reg = (0.0 * pred).mean()

    # Guard the gradient-loss branch on par with its conf/reg siblings above:
    # multi-scale gradient/normal computations can go non-finite from degenerate
    # patches (e.g. all-invalid tiles at fine scales, div-by-near-zero normal
    # normalization) and without this the nan would leak straight into total_loss.
    loss_grad = check_and_fix_inf_nan(loss_grad, f"loss_grad_{loss_name}")

    return loss_conf, loss_grad, loss_reg


def _gradient_loss_sum_count(
    prediction, target, mask, conf=None, gamma=1.0, alpha=0.2,
):
    """Numerator/denominator form of :func:`gradient_loss`."""
    mask = mask[..., None].expand(-1, -1, -1, prediction.shape[-1])
    divisor = mask.sum()
    diff = mask * (prediction - target)
    grad_x = (diff[:, :, 1:] - diff[:, :, :-1]).abs()
    mask_x = mask[:, :, 1:] * mask[:, :, :-1]
    grad_x = (mask_x * grad_x).clamp(max=100)
    grad_y = (diff[:, 1:, :] - diff[:, :-1, :]).abs()
    mask_y = mask[:, 1:, :] * mask[:, :-1, :]
    grad_y = (mask_y * grad_y).clamp(max=100)
    if conf is not None:
        conf = conf[..., None].expand_as(mask)
        conf_x = conf[:, :, 1:]
        conf_y = conf[:, 1:, :]
        grad_x = gamma * grad_x * conf_x - alpha * torch.log(conf_x)
        grad_y = gamma * grad_y * conf_y - alpha * torch.log(conf_y)
    return grad_x.sum() + grad_y.sum(), divisor


def distributed_quantile_filtered_mean(
    local_values,
    valid_range,
    group,
    *,
    min_elements=1000,
    hard_max=100,
    average_gradients_across_group=False,
    local_gate_count=None,
    min_count=1,
):
    """Exact distributed ``filter_by_quantile(...).mean()`` for <100M values.

    The detached float32 values are radix-selected via four 256-bin histogram
    reductions. This preserves the historical nearest-kth threshold and strict
    comparison while keeping communication constant-size and dense values local.
    """
    if (
        group is None
        or not dist.is_available()
        or not dist.is_initialized()
        or dist.get_world_size(group=group) == 1
    ):
        result = quantile_filtered_mean(
            local_values, valid_range, min_elements, hard_max
        )
        gate_count = torch.as_tensor(
            local_values.numel() if local_gate_count is None else local_gate_count,
            device=local_values.device,
        )
        return torch.where(gate_count >= min_count, result, local_values.sum() * 0.0)

    flat = local_values.reshape(-1)
    world_size = dist.get_world_size(group=group)
    local_count_t = torch.tensor(flat.numel(), device=flat.device, dtype=torch.long)
    global_count_t = local_count_t.clone()
    dist.all_reduce(global_count_t, op=dist.ReduceOp.SUM, group=group)
    global_count = int(global_count_t.item())
    if global_count == 0:
        return flat.sum() * 0.0
    if global_count <= int(min_elements) or valid_range is None or float(valid_range) <= 0:
        return distributed_mean_from_local_sum(
            flat.sum(),
            local_count_t,
            group,
            average_gradients_across_group=average_gradients_across_group,
            local_gate_count=local_gate_count,
            min_count=min_count,
        )
    if global_count > 100_000_000:
        raise ValueError("distributed quantile requires fewer than 100M values")

    values = flat.clamp(max=hard_max)
    detached = values.detach().to(torch.float32).contiguous()
    raw = detached.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    ordered = torch.where(
        (raw & 0x80000000) != 0,
        (~raw) & 0xFFFFFFFF,
        raw ^ 0x80000000,
    )
    kth_zero_based = round(float(valid_range) * (global_count - 1))
    remaining_rank = kth_zero_based
    active = torch.ones_like(ordered, dtype=torch.bool)
    prefix = 0
    for shift in (24, 16, 8, 0):
        digit = ((ordered >> shift) & 0xFF).to(torch.long)
        histogram = torch.bincount(
            digit[active], minlength=256
        ).to(torch.long)
        dist.all_reduce(histogram, op=dist.ReduceOp.SUM, group=group)
        cumulative = histogram.cumsum(0)
        bucket = int(torch.searchsorted(
            cumulative, cumulative.new_tensor(remaining_rank + 1)
        ).item())
        before = int(cumulative[bucket - 1].item()) if bucket else 0
        remaining_rank -= before
        active &= digit == bucket
        prefix |= bucket << shift
    ordered_threshold = prefix
    if ordered_threshold & 0x80000000:
        raw_threshold = ordered_threshold ^ 0x80000000
    else:
        raw_threshold = (~ordered_threshold) & 0xFFFFFFFF
    signed_threshold = (
        raw_threshold
        if raw_threshold < 0x80000000
        else raw_threshold - 0x100000000
    )
    threshold = torch.tensor(
        signed_threshold, device=values.device, dtype=torch.int32
    ).view(torch.float32).to(values.dtype)

    selected = values < threshold
    selected_f = selected.to(values.dtype)
    selected_sum = (values * selected_f).sum()
    selected_count = selected.sum()
    fallback_sum = values.sum()
    if local_gate_count is None:
        local_gate_count = local_count_t
    stats = torch.stack([
        selected_sum.detach().to(torch.float64),
        selected_count.detach().to(torch.float64),
        fallback_sum.detach().to(torch.float64),
        local_gate_count.detach().to(torch.float64),
    ])
    dist.all_reduce(stats, op=dist.ReduceOp.SUM, group=group)
    use_selected = stats[1] > int(min_elements)
    denominator = torch.where(
        use_selected, stats[1], stats[1].new_tensor(global_count)
    ).clamp_min(1)
    local_sum = torch.where(use_selected, selected_sum, fallback_sum)
    grad_scale = world_size if average_gradients_across_group else 1
    surrogate = local_sum * grad_scale / denominator.to(values.dtype)
    global_sum = torch.where(use_selected, stats[0], stats[2])
    value = (global_sum / denominator).to(values.dtype)
    result = value + surrogate - surrogate.detach()
    return torch.where(stats[3] >= min_count, result, local_sum * 0.0)


def distributed_regression_loss(
    pred,
    gt,
    mask,
    group,
    *,
    conf=None,
    gradient_loss_fn=None,
    gamma=1.0,
    alpha=0.2,
    valid_range=-1,
    loss_name="depth",
    loss_type="L2",
    local_gate_count=None,
):
    """Distributed equivalent of regression_loss for frame-sharded tensors."""
    if loss_type == "L2":
        loss_reg_values = torch.norm(gt[mask] - pred[mask], dim=-1)
    elif loss_type == "L1":
        loss_reg_values = torch.abs(gt[mask] - pred[mask]).sum(dim=-1)
    else:
        raise ValueError(f"unsupported loss_type={loss_type!r}")
    loss_reg_values = check_and_fix_inf_nan(
        loss_reg_values, f"loss_reg_{loss_name}"
    )
    if conf is not None:
        conf_values = conf[mask]
        loss_conf_values = (
            gamma * loss_reg_values * conf_values
            - alpha * torch.log(conf_values)
        )
        loss_conf_values = check_and_fix_inf_nan(
            loss_conf_values, f"loss_conf_{loss_name}"
        )
    else:
        loss_conf_values = loss_reg_values * 0.0

    # DepthLoss gates on the original mask, before ignoring datasets.
    local_valid_count = mask.sum() if local_gate_count is None else local_gate_count

    def reduce_values(values):
        if valid_range is not None and float(valid_range) > 0:
            return distributed_quantile_filtered_mean(
                values,
                valid_range,
                group,
                average_gradients_across_group=False,
                local_gate_count=local_valid_count,
                min_count=100,
            )
        return distributed_mean_from_local_sum(
            values.sum(),
            values.new_tensor(values.numel(), dtype=torch.long),
            group,
            average_gradients_across_group=False,
            local_gate_count=local_valid_count,
            min_count=100,
        )

    loss_conf = reduce_values(loss_conf_values)
    loss_reg = reduce_values(loss_reg_values)
    loss_grad = pred.sum() * 0.0
    if gradient_loss_fn is not None:
        if gradient_loss_fn != "grad":
            raise ValueError(
                "frame-sharded regression currently supports gradient_loss_fn='grad'"
            )
        bb, ss, hh, ww, nc = pred.shape
        pred_flat = pred.reshape(bb * ss, hh, ww, nc)
        gt_flat = gt.reshape(bb * ss, hh, ww, nc)
        mask_flat = mask.reshape(bb * ss, hh, ww)
        conf_flat = (
            conf.reshape(bb * ss, hh, ww)
            if conf is not None and "conf" in gradient_loss_fn
            else None
        )
        for scale in range(4):
            step = 2 ** scale
            local_sum, local_count = _gradient_loss_sum_count(
                pred_flat[:, ::step, ::step],
                gt_flat[:, ::step, ::step],
                mask_flat[:, ::step, ::step],
                conf=(
                    conf_flat[:, ::step, ::step]
                    if conf_flat is not None else None
                ),
                gamma=gamma,
                alpha=alpha,
            )
            loss_grad = loss_grad + distributed_mean_from_local_sum(
                local_sum,
                local_count,
                group,
                average_gradients_across_group=False,
                local_gate_count=local_valid_count,
                min_count=100,
            )
        loss_grad = loss_grad / 4
    return loss_conf, check_and_fix_inf_nan(loss_grad, f"loss_grad_{loss_name}"), loss_reg


def gradient_loss_multi_scale_wrapper(prediction, target, mask, scales=4, gradient_loss_fn = None, conf=None, intrinsics=None):
    """
    Multi-scale gradient loss wrapper. Applies gradient loss at multiple scales by subsampling the input.
    This helps capture both fine and coarse spatial structures.

    Args:
        prediction: (B, H, W, C) predicted values
        target: (B, H, W, C) ground truth values
        mask: (B, H, W) valid pixel mask
        scales: Number of scales to use
        gradient_loss_fn: Gradient loss function to apply
        conf: (B, H, W) confidence weights (optional)
        intrinsics: (B, 3, 3) camera intrinsics (optional)
    """
    total = 0
    for scale in range(scales):
        step = pow(2, scale)  # Subsample by 2^scale

        current_intrinsics = None
        if intrinsics is not None:
            # Scale intrinsics for the subsampled grid
            current_intrinsics = intrinsics.clone()
            current_intrinsics[:, 0, 0] /= step # fx
            current_intrinsics[:, 1, 1] /= step # fy
            current_intrinsics[:, 0, 2] /= step # cx
            current_intrinsics[:, 1, 2] /= step # cy

        total += gradient_loss_fn(
            prediction[:, ::step, ::step],
            target[:, ::step, ::step],
            mask[:, ::step, ::step],
            conf=conf[:, ::step, ::step] if conf is not None else None,
            intrinsics=current_intrinsics
        )

    total = total / scales
    return total


def gradient_loss(prediction, target, mask, conf=None, gamma=1.0, alpha=0.2, **kwargs):
    """
    Gradient-based loss. Computes the L1 difference between adjacent pixels in x and y directions.

    Args:
        prediction: (B, H, W, C) predicted values
        target: (B, H, W, C) ground truth values
        mask: (B, H, W) valid pixel mask
        conf: (B, H, W) confidence weights (optional)
        gamma: Weight for confidence loss
        alpha: Weight for confidence regularization
    """
    # Expand mask to match prediction channels
    mask = mask[..., None].expand(-1, -1, -1, prediction.shape[-1])
    M = torch.sum(mask, (1, 2, 3))

    # Compute difference between prediction and target
    diff = prediction - target
    diff = torch.mul(mask, diff)

    # Compute gradients in x direction (horizontal)
    grad_x = torch.abs(diff[:, :, 1:] - diff[:, :, :-1])
    mask_x = torch.mul(mask[:, :, 1:], mask[:, :, :-1])
    grad_x = torch.mul(mask_x, grad_x)

    # Compute gradients in y direction (vertical)
    grad_y = torch.abs(diff[:, 1:, :] - diff[:, :-1, :])
    mask_y = torch.mul(mask[:, 1:, :], mask[:, :-1, :])
    grad_y = torch.mul(mask_y, grad_y)

    # Clamp gradients to prevent outliers
    grad_x = grad_x.clamp(max=100)
    grad_y = grad_y.clamp(max=100)

    # Apply confidence weighting if provided
    if conf is not None:
        conf = conf[..., None].expand(-1, -1, -1, prediction.shape[-1])
        conf_x = conf[:, :, 1:]
        conf_y = conf[:, 1:, :]

        grad_x = gamma * grad_x * conf_x - alpha * torch.log(conf_x)
        grad_y = gamma * grad_y * conf_y - alpha * torch.log(conf_y)

    # Sum gradients and normalize by number of valid pixels
    grad_loss = torch.sum(grad_x, (1, 2, 3)) + torch.sum(grad_y, (1, 2, 3))
    divisor = torch.sum(M)

    grad_loss = torch.sum(grad_loss) / divisor.clamp_min(1)
    return torch.where(divisor > 0, grad_loss, grad_loss * 0.0)


def normal_loss(prediction, target, mask, cos_eps=1e-8, conf=None, gamma=1.0, alpha=0.2, intrinsics=None):
    """
    Surface normal-based loss for geometric consistency.

    Computes surface normals from 3D point maps using cross products of neighboring points,
    then measures the angle between predicted and ground truth normals.

    Args:
        prediction: (B, H, W, 3) predicted 3D coordinates/points
        target: (B, H, W, 3) ground-truth 3D coordinates/points
        mask: (B, H, W) valid pixel mask
        cos_eps: Epsilon for numerical stability in cosine computation
        conf: (B, H, W) confidence weights (optional)
        gamma: Weight for confidence loss
        alpha: Weight for confidence regularization
        intrinsics: (B, 3, 3) camera intrinsics
    """
    # Convert point maps to surface normals using cross products
    pred_normals, pred_valids = point_map_to_normal(prediction, mask, eps=cos_eps, intrinsics=intrinsics)
    gt_normals,   gt_valids   = point_map_to_normal(target,     mask, eps=cos_eps, intrinsics=intrinsics)

    # Only consider regions where both predicted and GT normals are valid
    all_valid = pred_valids & gt_valids  # shape: (4, B, H, W)

    # Early return if not enough valid points
    divisor = torch.sum(all_valid)
    if divisor < 10:
        return torch.tensor(0.0, device=prediction.device, dtype=prediction.dtype)

    # Extract valid normals
    pred_normals = pred_normals[all_valid].clone()
    gt_normals = gt_normals[all_valid].clone()

    # Compute cosine similarity between corresponding normals
    dot = torch.sum(pred_normals * gt_normals, dim=-1)

    # Clamp dot product to [-1, 1] for numerical stability
    dot = torch.clamp(dot, -1 + cos_eps, 1 - cos_eps)

    # Compute loss as 1 - cos(theta), instead of arccos(dot) for numerical stability
    loss = 1 - dot

    # Return mean loss if we have enough valid points
    if loss.numel() < 10:
        return torch.tensor(0.0, device=prediction.device, dtype=prediction.dtype)
    else:
        loss = check_and_fix_inf_nan(loss, "normal_loss")

        if conf is not None:
            # Apply confidence weighting
            conf = conf[None, ...].expand(4, -1, -1, -1)
            conf = conf[all_valid].clone()

            loss = gamma * loss * conf - alpha * torch.log(conf)
            return loss.mean()
        else:
            return loss.mean()


def batched_masked_per_frame_quantile_stats(
    value_mask_pairs, valid_range, min_elements=1000, hard_max=100,
    quantile_chunk_rows=64,
):
    """Return per-group sums/counts of quantile-filtered frame means.

    Each ``(values, mask)`` pair has shape ``[B, S, ...]``. The function
    flattens batch+spatial dimensions per temporal frame and computes quantiles
    in bounded row chunks. Thresholds remain independent per group and frame.

    ``torch.nanquantile`` may allocate a large sorting workspace proportional
    to the complete ``[groups*S, B*H*W]`` input. For a 320-frame sample with
    depth2pcd plus horizontal/vertical PGM, the old single call could need
    multiple GiB near the end of the forward pass. Chunking rows bounds that
    temporary allocation without changing the reduction semantics.

    The semantics match :func:`filter_by_quantile`: rows with at most
    ``min_elements`` skip filtering; eligible rows use a strict ``< threshold``
    mask only when more than ``min_elements`` survive, otherwise they fall back
    to the clamped unfiltered row. Group outputs are equal-weight means over
    temporal frames that contain at least one valid element.
    """
    if not value_mask_pairs:
        raise ValueError("value_mask_pairs must be non-empty")
    quantile_chunk_rows = int(quantile_chunk_rows)
    if quantile_chunk_rows <= 0:
        raise ValueError("quantile_chunk_rows must be positive")

    batch_size = seq_len = None
    group_sums = []
    group_counts = []
    zero = None
    for values, mask in value_mask_pairs:
        if values.shape != mask.shape:
            raise ValueError(
                f"values shape {values.shape} != mask shape {mask.shape}"
            )
        if values.ndim < 3:
            raise ValueError("expected values/mask shaped [B, S, ...]")
        if batch_size is None:
            batch_size, seq_len = values.shape[:2]
        elif values.shape[:2] != (batch_size, seq_len):
            raise ValueError("all groups must share B and S")
        # [B,S,...] -> [S,B*...] so each row is one temporal frame.
        row = values.transpose(0, 1).reshape(seq_len, -1)
        row_mask = mask.transpose(0, 1).reshape(seq_len, -1).bool()
        row_mask = row_mask & torch.isfinite(row)
        zero = values.sum() * 0.0 if zero is None else zero + values.sum() * 0.0

        row_mean_parts = []
        row_valid_parts = []
        for start in range(0, seq_len, quantile_chunk_rows):
            end = min(start + quantile_chunk_rows, seq_len)
            chunk = row[start:end]
            chunk_mask = row_mask[start:end]
            counts = chunk_mask.sum(dim=1)
            eligible = counts > int(min_elements)
            clamped = chunk.clamp(max=hard_max)

            quantile_mask = chunk_mask
            use_quantile = torch.zeros_like(eligible)
            if valid_range is not None and float(valid_range) > 0:
                # Run the quantile kernel for the complete bounded chunk.
                # The previous ``eligible.any()`` Python condition forced a
                # GPU->CPU synchronization once per chunk, and selecting the
                # eligible rows added several small indexing kernels. Rows
                # below ``min_elements`` still use the original fallback
                # reduction via ``use_quantile`` below, so computing their
                # unused thresholds does not change the result. Peak workspace
                # remains bounded by ``quantile_chunk_rows``.
                quantile_input = torch.where(
                    chunk_mask,
                    clamped,
                    torch.full_like(clamped, float("nan")),
                ).detach()
                thresholds = torch.nanquantile(
                    quantile_input,
                    float(valid_range),
                    dim=1,
                    interpolation="nearest",
                ).clamp(max=hard_max)
                quantile_mask = (
                    chunk_mask
                    & (clamped < thresholds[:, None])
                )
                quantile_counts = quantile_mask.sum(dim=1)
                use_quantile = (
                    eligible & (quantile_counts > int(min_elements))
                )

            # filter_by_quantile clamps eligible rows before either filtered or
            # fallback reduction, while short rows are returned unchanged.
            reduction_values = torch.where(
                eligible[:, None], clamped, chunk
            )
            selected = torch.where(
                use_quantile[:, None], quantile_mask, chunk_mask
            )
            selected_f = selected.to(reduction_values.dtype)
            row_sums = (reduction_values * selected_f).sum(dim=1)
            row_counts = selected_f.sum(dim=1)
            row_mean_parts.append(row_sums / row_counts.clamp_min(1.0))
            row_valid_parts.append(row_counts > 0)

        row_means = torch.cat(row_mean_parts)
        row_valid = torch.cat(row_valid_parts)
        group_sum = (
            row_means * row_valid.to(row_means.dtype)
        ).sum()
        group_count = row_valid.sum()
        group_sums.append(group_sum)
        group_counts.append(group_count)

    return torch.stack(group_sums), torch.stack(group_counts)


def batched_masked_per_frame_quantile_mean(
    value_mask_pairs, valid_range, min_elements=1000, hard_max=100,
    quantile_chunk_rows=64,
):
    """Memory-bounded per-frame quantile-filtered means for multiple groups."""
    group_sums, group_counts = batched_masked_per_frame_quantile_stats(
        value_mask_pairs,
        valid_range,
        min_elements=min_elements,
        hard_max=hard_max,
        quantile_chunk_rows=quantile_chunk_rows,
    )
    return torch.where(
        group_counts > 0,
        group_sums / group_counts.clamp_min(1).to(group_sums.dtype),
        group_sums * 0.0,
    )


def distributed_mean_from_local_sum(
    local_sum,
    local_count,
    group,
    *,
    average_gradients_across_group=True,
    local_gate_count=None,
    min_count=1,
):
    """Build a global mean while retaining only the local autograd graph.

    ``local_sum`` is the differentiable contribution computed by this rank and
    ``local_count`` is its detached normalization count.  Only detached scalar
    statistics are all-reduced.  The returned value is identical on every rank.

    FSDP/DDP averages parameter gradients across replicated ranks.  Therefore
    the local surrogate gradient is multiplied by the process-group size so
    that the later average equals the gradient of the global sum/count.  Set
    ``average_gradients_across_group=False`` for callers whose outer reducer
    sums rather than averages gradients.
    """
    if not torch.is_tensor(local_count):
        local_count = torch.as_tensor(
            local_count, device=local_sum.device, dtype=torch.long
        )
    local_count = local_count.to(device=local_sum.device)
    if local_gate_count is None:
        local_gate_count = local_count
    elif not torch.is_tensor(local_gate_count):
        local_gate_count = torch.as_tensor(
            local_gate_count, device=local_sum.device, dtype=torch.long
        )
    local_gate_count = local_gate_count.to(device=local_sum.device)
    if (
        group is None
        or not dist.is_available()
        or not dist.is_initialized()
        or dist.get_world_size(group=group) == 1
    ):
        return torch.where(
            local_gate_count >= min_count,
            local_sum / local_count.clamp_min(1).to(local_sum.dtype),
            local_sum * 0.0,
        )

    # Pack the detached statistics into one tiny collective. Float64 exactly
    # represents all practical pixel/frame counts and preserves the local
    # float32 sum exactly on conversion, while avoiding three latency-bound
    # all-reduces for every loss component.
    stats = torch.stack(
        [
            local_sum.detach().to(torch.float64),
            local_count.detach().to(torch.float64),
            local_gate_count.detach().to(torch.float64),
        ]
    )
    dist.all_reduce(stats, op=dist.ReduceOp.SUM, group=group)
    global_sum = stats[0].to(local_sum.dtype)
    global_count = stats[1]
    global_gate_count = stats[2]
    denominator = global_count.clamp_min(1).to(local_sum.dtype)
    world_size = dist.get_world_size(group=group)
    grad_scale = world_size if average_gradients_across_group else 1
    local_surrogate = local_sum * grad_scale / denominator
    global_value = global_sum / denominator
    result = global_value + local_surrogate - local_surrogate.detach()
    return torch.where(
        global_gate_count >= min_count, result, local_sum * 0.0
    )


def filter_by_quantile(loss_tensor, valid_range, min_elements=1000, hard_max=100):
    """
    Filter loss tensor by keeping only values below a certain quantile threshold.

    This helps remove outliers that could destabilize training.

    Args:
        loss_tensor: Tensor containing loss values
        valid_range: Float between 0 and 1 indicating the quantile threshold
        min_elements: Minimum number of elements required to apply filtering
        hard_max: Maximum allowed value for any individual loss

    Returns:
        Filtered and clamped loss tensor
    """
    if loss_tensor.numel() <= min_elements:
        # Too few elements, just return as-is
        return loss_tensor

    # Randomly sample if tensor is too large to avoid memory issues
    if loss_tensor.numel() > 100000000:
        # Flatten and randomly select 1M elements
        indices = torch.randperm(loss_tensor.numel(), device=loss_tensor.device)[:1_000_000]
        loss_tensor = loss_tensor.view(-1)[indices]

    # First clamp individual values to prevent extreme outliers
    loss_tensor = loss_tensor.clamp(max=hard_max)

    # Compute quantile threshold
    quantile_thresh = torch_quantile(loss_tensor.detach(), valid_range)
    # Cap the threshold at hard_max. Use clamp (a device-side op) rather than the
    # Python built-in min(): min(tensor, int) evaluates `tensor < int` on the host,
    # forcing a GPU->CPU sync (aten::item -> cudaStreamSynchronize) every call.
    quantile_thresh = quantile_thresh.clamp(max=hard_max)

    # Apply quantile filtering if enough elements remain
    quantile_mask = loss_tensor < quantile_thresh
    if quantile_mask.sum() > min_elements:
        return loss_tensor[quantile_mask]
    return loss_tensor


def quantile_filtered_mean(
    loss_tensor,
    valid_range,
    min_elements=1000,
    hard_max=100,
):
    """Return ``filter_by_quantile(...).mean()`` without a CUDA sync.

    The legacy helper returns a dynamically sized tensor and uses a Python
    boolean to choose its fallback, forcing a device synchronization. Loss
    callers only need the final scalar, so both candidate means can be reduced
    on-device and selected with ``torch.where``.
    """
    if loss_tensor.numel() == 0:
        return loss_tensor.sum() * 0.0
    if loss_tensor.numel() <= int(min_elements):
        return loss_tensor.mean()
    if loss_tensor.numel() > 100000000:
        indices = torch.randperm(
            loss_tensor.numel(), device=loss_tensor.device
        )[:1_000_000]
        loss_tensor = loss_tensor.reshape(-1)[indices]

    loss_tensor = loss_tensor.clamp(max=hard_max)
    threshold = torch_quantile(
        loss_tensor.detach(), valid_range
    ).clamp(max=hard_max)
    selected = loss_tensor < threshold
    selected_f = selected.to(loss_tensor.dtype)
    selected_count = selected_f.sum()
    selected_mean = (
        (loss_tensor * selected_f).sum()
        / selected_count.clamp_min(1.0)
    )
    return torch.where(
        selected_count > int(min_elements),
        selected_mean,
        loss_tensor.mean(),
    )


def torch_quantile(
    input,
    q,
    dim = None,
    keepdim: bool = False,
    *,
    interpolation: str = "nearest",
    out: torch.Tensor = None,
) -> torch.Tensor:
    """Better torch.quantile for one SCALAR quantile.

    Normally uses ``torch.kthvalue``. Better than torch.quantile because:
        - No 2**24 input size limit (pytorch/issues/67592),
        - Much faster, at least on big input sizes.

    CUDA ``kthvalue`` has no deterministic implementation. Under strict
    deterministic mode, sort the values and select the same order statistic
    instead. Quantile thresholds in the loss path are detached, so this keeps
    the threshold and downstream gradient mask unchanged while allowing
    ``torch.use_deterministic_algorithms(True)`` to remain fail-fast.

    Arguments:
        input (torch.Tensor): See torch.quantile.
        q (float): See torch.quantile. Supports only scalar input
            currently.
        dim (int | None): See torch.quantile.
        keepdim (bool): See torch.quantile. Supports only False
            currently.
        interpolation: {"nearest", "lower", "higher"}
            See torch.quantile.
        out (torch.Tensor | None): See torch.quantile. Supports only
            None currently.
    """
    # https://github.com/pytorch/pytorch/issues/64947
    # Sanitization: q
    try:
        q = float(q)
        assert 0 <= q <= 1
    except Exception:
        raise ValueError(f"Only scalar input 0<=q<=1 is currently supported (got {q})!")

    # Handle dim=None case
    if dim_was_none := dim is None:
        dim = 0
        input = input.reshape((-1,) + (1,) * (input.ndim - 1))

    # Set interpolation method
    if interpolation == "nearest":
        inter = round
    elif interpolation == "lower":
        inter = floor
    elif interpolation == "higher":
        inter = ceil
    else:
        raise ValueError(
            "Supported interpolations currently are {'nearest', 'lower', 'higher'} "
            f"(got '{interpolation}')!"
        )

    # Validate out parameter
    if out is not None:
        raise ValueError(f"Only None value is currently supported for out (got {out})!")

    # Compute k-th value
    k = inter(q * (input.shape[dim] - 1)) + 1
    if input.is_cuda and torch.are_deterministic_algorithms_enabled():
        out = input.sort(dim=dim).values.narrow(dim, k - 1, 1)
    else:
        out = torch.kthvalue(input, k, dim, keepdim=True, out=out)[0]

    # Handle keepdim and dim=None cases
    if keepdim:
        return out
    if dim_was_none:
        return out.squeeze()
    else:
        return out.squeeze(dim)

    return out


class Backprojection(nn.Module):
    """Layer to backproject a depth image given the camera intrinsics
    Attributes
        xy (Nx3x(HxW)): homogeneous pixel coordinates on regular grid
    """
    def __init__(self, height, width):
        """
        Args:
            height (int): image height
            width (int): image width
        """
        super(Backprojection, self).__init__()

        self.height = height
        self.width = width

        # generate regular grid
        meshgrid = np.meshgrid(range(self.width), range(self.height), indexing='xy')
        id_coords = np.stack(meshgrid, axis=0).astype(np.float32)
        id_coords = torch.tensor(id_coords, device="cuda")

        # generate homogeneous pixel coordinates
        # self.ones = nn.Parameter(torch.ones(1, 1, self.height * self.width),
        #                          requires_grad=False)
        ones = torch.ones(1, 1, self.height * self.width, device="cuda")
        xy = torch.unsqueeze(
            torch.stack([id_coords[0].view(-1), id_coords[1].view(-1)], 0),
            0
            )
        xy = torch.cat([xy, ones], 1)
        #self.xy = nn.Parameter(self.xy, requires_grad=False)
        self.register_buffer('xy', xy, persistent=False)
        self.register_buffer('ones', ones, persistent=False)

        # for virtual camera only
        horizontal_angle_range=[195.0, -15.0]
        vertical_angle_range=[150.0, 0.0]

        horizontal_sample_num=641
        vertical_sample_num=481

        self.horizontal_angle_range = horizontal_angle_range
        self.vertical_angle_range = vertical_angle_range
        self.horizontal_sample_num = horizontal_sample_num
        self.vertical_sample_num = vertical_sample_num

        self.horizontal_step = (self.horizontal_angle_range[1] - self.horizontal_angle_range[0]) / (
            self.horizontal_sample_num - 1)
        self.vertical_step = (self.vertical_angle_range[1] - self.vertical_angle_range[0]) / (
            self.vertical_sample_num - 1)

        self.horizontal_samples = np.arange(self.horizontal_angle_range[0], self.horizontal_angle_range[1],
                                            self.horizontal_step)
        self.vertical_samples = np.arange(self.vertical_angle_range[0], self.vertical_angle_range[1],
                                          self.vertical_step)

        horizontal_samples_in_rad = self.horizontal_samples / 180.0 * np.pi
        vertical_samples_in_rad = self.vertical_samples / 180.0 * np.pi

        virt_H = len(self.vertical_samples)
        virt_W = len(self.horizontal_samples)

        self.virt_H, self.virt_W = virt_H, virt_W

        cos_theta = np.tile(np.cos(vertical_samples_in_rad).reshape(-1, 1), (1, virt_W))
        sin_theta = np.tile(np.sin(vertical_samples_in_rad).reshape(-1, 1), (1, virt_W))
        cos_phi = np.tile(np.cos(horizontal_samples_in_rad).reshape(1, -1), (virt_H, 1))
        sin_phi = np.tile(np.sin(horizontal_samples_in_rad).reshape(1, -1), (virt_H, 1))

        x = (sin_theta * cos_phi).reshape(1, virt_H, virt_W)
        y = cos_theta.reshape(1, virt_H, virt_W)
        z = (sin_theta * sin_phi).reshape(1, virt_H, virt_W)

        self.dir_in_virt_cam = np.concatenate((x, y, z), axis=0)
        self.dir_in_virt_cam = self.dir_in_virt_cam.reshape(3, self.virt_H * self.virt_W)


    def forward(self, depth, inv_K, img_like_out=False):
        """
        Args:
            depth (Nx1xHxW): depth map
            inv_K (Nx4x4): inverse camera intrinsics
            img_like_out (bool): if True, the output shape is Nx4xHxW; else Nx4x(HxW)
        Returns:
            points (Nx4x(HxW)): 3D points in homogeneous coordinates
        """
        depth = depth.contiguous()

        xy = self.xy.repeat(depth.shape[0], 1, 1)
        ones = self.ones.repeat(depth.shape[0],1,1)

        points = torch.matmul(inv_K[:, :3, :3], xy)
        points = depth.view(depth.shape[0], 1, -1) * points
        points = torch.cat([points, ones], 1)

        if img_like_out:
            points = points.reshape(depth.shape[0], 4, self.height, self.width)
        return points


def get_surface_normalv2(xyz, patch_size=5, mask_valid=None):
    """
    xyz: xyz coordinates, in [b, h, w, c]
    patch: [p1, p2, p3,
            p4, p5, p6,
            p7, p8, p9]
    surface_normal = [(p9-p1) x (p3-p7)] + [(p6-p4) - (p8-p2)]
    return: normal [h, w, 3, b]
    """
    b, h, w, c = xyz.shape
    half_patch = patch_size // 2

    if mask_valid == None:
        mask_valid = xyz[:, :, :, 2] > 0 # [b, h, w]
    mask_pad = torch.zeros((b, h + patch_size - 1, w + patch_size - 1), device=mask_valid.device).bool()
    mask_pad[:, half_patch:-half_patch, half_patch:-half_patch] = mask_valid

    xyz_pad = torch.zeros((b, h + patch_size - 1, w + patch_size - 1, c), dtype=xyz.dtype, device=xyz.device)
    xyz_pad[:, half_patch:-half_patch, half_patch:-half_patch, :] = xyz

    xyz_left = xyz_pad[:, half_patch:half_patch + h, :w, :]  # p4
    xyz_right = xyz_pad[:, half_patch:half_patch + h, -w:, :]  # p6
    xyz_top = xyz_pad[:, :h, half_patch:half_patch + w, :]  # p2
    xyz_bottom = xyz_pad[:, -h:, half_patch:half_patch + w, :]  # p8
    xyz_horizon = xyz_left - xyz_right  # p4p6
    xyz_vertical = xyz_top - xyz_bottom  # p2p8

    xyz_left_in = xyz_pad[:, half_patch:half_patch + h, 1:w+1, :]  # p4
    xyz_right_in = xyz_pad[:, half_patch:half_patch + h, patch_size-1:patch_size-1+w, :]  # p6
    xyz_top_in = xyz_pad[:, 1:h+1, half_patch:half_patch + w, :]  # p2
    xyz_bottom_in = xyz_pad[:, patch_size-1:patch_size-1+h, half_patch:half_patch + w, :]  # p8
    xyz_horizon_in = xyz_left_in - xyz_right_in  # p4p6
    xyz_vertical_in = xyz_top_in - xyz_bottom_in  # p2p8

    n_img_1 = torch.cross(xyz_horizon_in, xyz_vertical_in, dim=3)
    n_img_2 = torch.cross(xyz_horizon, xyz_vertical, dim=3)

    # re-orient normals consistently
    orient_mask = torch.sum(n_img_1 * xyz, dim=3) > 0
    n_img_1[orient_mask] *= -1
    orient_mask = torch.sum(n_img_2 * xyz, dim=3) > 0
    n_img_2[orient_mask] *= -1

    n_img1_L2 = torch.sqrt(torch.sum(n_img_1 ** 2, dim=3, keepdim=True)  + 1e-4)
    n_img1_norm = n_img_1 / (n_img1_L2 + 1e-8)

    n_img2_L2 = torch.sqrt(torch.sum(n_img_2 ** 2, dim=3, keepdim=True)  + 1e-4)
    n_img2_norm = n_img_2 / (n_img2_L2 + 1e-8)

    # average 2 norms
    n_img_aver = n_img1_norm + n_img2_norm
    n_img_aver_L2 = torch.sqrt(torch.sum(n_img_aver ** 2, dim=3, keepdim=True) + 1e-4)
    n_img_aver_norm = n_img_aver / (n_img_aver_L2 + 1e-8)
    # re-orient normals consistently
    orient_mask = torch.sum(n_img_aver_norm * xyz, dim=3) > 0
    n_img_aver_norm[orient_mask] *= -1

    # get mask for normals
    mask_p4p6 = mask_pad[:, half_patch:half_patch + h, :w] & mask_pad[:, half_patch:half_patch + h, -w:]
    mask_p2p8 = mask_pad[:, :h, half_patch:half_patch + w] & mask_pad[:, -h:, half_patch:half_patch + w]
    mask_normal = mask_p2p8 & mask_p4p6
    n_img_aver_norm[~mask_normal] = 0

    return n_img_aver_norm.permute(0, 3, 1, 2).contiguous(), mask_normal[:, None, :, :] # [b, h, w, 3]
