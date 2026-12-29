"""Core geometry and regression loss primitives for WorldMirror 3."""
from __future__ import annotations

import torch

from wm_common.utils.normals import Depth2Normal as Depth2Normal


def check_and_fix_inf_nan(tensor: torch.Tensor, name: str, hard_max: float | None = 100.0) -> torch.Tensor:
    """Replace non-finite values with 0 and optionally clamp magnitude."""
    tensor = torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)
    if hard_max is not None:
        tensor = tensor.clamp(min=-hard_max, max=hard_max)
    return tensor


def dataset_keep_mask(names, ignored, batch_size: int, device: torch.device) -> torch.Tensor:
    """One decision per sample, shared across its views."""
    if not ignored or names is None:
        return torch.ones(batch_size, dtype=torch.bool, device=device)
    if isinstance(ignored, str):
        ignored = (ignored,)
    if isinstance(names, str):
        names = [names] * batch_size
    if len(names) != batch_size:
        raise ValueError(f"Expected {batch_size} dataset names, got {len(names)}")
    return torch.tensor([name not in ignored for name in names], dtype=torch.bool, device=device)


def filter_by_quantile(values: torch.Tensor, valid_range: float, min_elements: int = 1000) -> torch.Tensor:
    """Trim strictly below the nearest order statistic, retaining enough supervision."""
    if values.numel() <= min_elements or valid_range <= 0:
        return values
    if values.numel() > 100_000_000:
        indices = torch.randperm(values.numel(), device=values.device)[:1_000_000]
        values = values.flatten()[indices]
    values = values.clamp(max=100)
    # kthvalue also works for maps larger than torch.quantile's 2**24 limit.
    k = round(valid_range * (values.numel() - 1)) + 1
    flat = values.detach().flatten()
    if flat.is_cuda and torch.are_deterministic_algorithms_enabled():
        # CUDA kthvalue has no deterministic kernel. k is one-based.
        threshold = flat.sort().values[k - 1]
    else:
        threshold = flat.kthvalue(k).values
    kept = values[values < threshold]
    return kept if kept.numel() > min_elements else values


def gradient_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    conf: torch.Tensor | None = None,
    gamma: float = 1.0,
    alpha: float = 0.2,
) -> torch.Tensor:
    """Finite-difference L1 spatial gradient loss on ``[N, H, W, C]`` tensors."""
    mask = mask[..., None].expand_as(prediction)
    diff = mask * (prediction - target)
    valid_x = mask[:, :, 1:] & mask[:, :, :-1]
    valid_y = mask[:, 1:] & mask[:, :-1]
    grad_x = (valid_x * (diff[:, :, 1:] - diff[:, :, :-1]).abs()).clamp(max=100)
    grad_y = (valid_y * (diff[:, 1:] - diff[:, :-1]).abs()).clamp(max=100)

    if conf is not None:
        conf = conf[..., None].expand_as(prediction)
        grad_x = gamma * grad_x * conf[:, :, 1:] - alpha * torch.log(conf[:, :, 1:])
        grad_y = gamma * grad_y * conf[:, 1:] - alpha * torch.log(conf[:, 1:])

    per_image = grad_x.sum((1, 2, 3)) + grad_y.sum((1, 2, 3))
    count = mask.sum()
    return torch.where(count > 0, per_image.sum() / count.clamp_min(1), prediction.new_zeros(()))


def multi_scale_gradient_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    scales: int = 4,
    conf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Average finite-difference gradient loss across ``scales`` power-of-two strides."""
    total = prediction.new_tensor(0.0)
    for scale in range(scales):
        step = 1 << scale
        p_s = prediction[:, ::step, ::step]
        t_s = target[:, ::step, ::step]
        m_s = mask[:, ::step, ::step]
        c_s = conf[:, ::step, ::step] if conf is not None else None
        total = total + gradient_loss(p_s, t_s, m_s, conf=c_s)
    return total / max(scales, 1)


def regression_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    mask: torch.Tensor,
    conf: torch.Tensor | None = None,
    gradient_loss_fn: str | None = "grad",
    gamma: float = 1.0,
    alpha: float = 0.2,
    valid_range: float = 0.98,
    loss_name: str = "depth",
    loss_type: str = "L2",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Confidence-weighted regression loss plus optional multi-scale gradient loss.

    Args:
        pred: ``[B, S, H, W, C]`` predictions.
        gt: ``[B, S, H, W, C]`` targets.
        mask: ``[B, S, H, W]`` boolean validity mask.
        conf: Optional ``[B, S, H, W]`` positive confidence weights.

    Returns:
        ``(loss_conf, loss_grad, loss_reg)`` scalar tensors.
    """
    diff = gt[mask] - pred[mask]
    if diff.numel() == 0:
        zero = diff.sum()
        return zero, zero, zero

    if loss_type == "L2":
        per_px = torch.norm(diff, dim=-1)
    elif loss_type == "L1":
        per_px = diff.abs().sum(dim=-1)
    else:
        raise ValueError(f"Unsupported loss_type: {loss_type!r}")

    per_px = check_and_fix_inf_nan(per_px, f"loss_reg_{loss_name}")
    if conf is not None:
        c_valid = conf[mask]
        per_px_conf = gamma * per_px * c_valid - alpha * torch.log(c_valid)
        per_px_conf = check_and_fix_inf_nan(per_px_conf, f"loss_conf_{loss_name}")
        loss_conf = filter_by_quantile(per_px_conf, valid_range).mean()
    else:
        loss_conf = pred.new_zeros(())

    loss_reg = filter_by_quantile(per_px, valid_range).mean()

    loss_grad = pred.new_zeros(())
    if gradient_loss_fn is not None and "grad" in gradient_loss_fn:
        b, s, h, w, c = pred.shape
        loss_grad = multi_scale_gradient_loss(
            pred.reshape(b * s, h, w, c),
            gt.reshape(b * s, h, w, c),
            mask.reshape(b * s, h, w),
            scales=4,
            conf=conf.reshape(b * s, h, w) if "conf" in gradient_loss_fn else None,
        )

    return loss_conf, loss_grad, loss_reg
