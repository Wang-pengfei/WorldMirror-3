# Scale solver adapted from ABot-Recon (Apache-2.0).
# Copyright 2025 the authors; Copyright 2026 ABot-Recon Authors.
# See the Apache License 2.0 in the repository root (LICENSE).
"""ABot-Recon-style point-derived scale for the depth/camera loss branches.

Reference: amap-cvlab/ABot-Recon, train commit
24d427bbd2eeb6072140de5683796ba626995e18, abot_recon/training/loss.py.
GT keeps the loader's gauge (including prefix-8 normalization). Our depth
model supplies local points by unprojection with GT intrinsics instead of an
independent XYZ head. Points can be aligned in each camera frame (the original
mode) or after transforming them to the shared world frame with predicted/GT
C2W poses. All frames in each logical sample estimate the scale. Only loss
inputs are transformed; inference/model outputs are not mutated.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

from delta3r.training.utils.dpt_sp import scale_grad_backward


class _FrameSum(torch.autograd.Function):
    """Sum frame-shard contributions, including partial downstream gradients."""

    @staticmethod
    def forward(ctx, value, group):
        ctx.group = group
        result = value.clone()
        dist.all_reduce(result, group=group)
        return result

    @staticmethod
    def backward(ctx, gradient):
        gradient = gradient.contiguous().clone()
        dist.all_reduce(gradient, group=ctx.group)
        return gradient, None


@torch.no_grad()
def weighted_l1_scale(predicted, target, weight):
    """Coordinate-wise weighted L1 scale via the weighted median of ratios.

    Matches ABot's sign conversion, 1e-7 divisor floor, lower weighted
    median, and absolute-value convention. No [0.1, 10] scale clamp or
    camera-distance fallback. Returns both the scale and solver validity.
    """
    source = predicted.flatten(1)
    destination = target.flatten(1)
    weights = weight[..., None].expand_as(predicted).flatten(1)
    sign = source.sign()
    source = source * sign
    destination = destination * sign
    ratios = destination / source.clamp_min(1e-7)
    order = ratios.argsort(dim=-1)
    sorted_ratios = ratios.gather(-1, order)
    sorted_weight = (source * weights).gather(-1, order)
    derivative = 2 * sorted_weight.cumsum(-1) - sorted_weight.sum(-1, keepdim=True)
    index = torch.searchsorted(
        derivative.contiguous(), torch.zeros_like(derivative[..., :1]), side="left"
    ).clamp_max(ratios.shape[-1] - 1)
    scale = sorted_ratios.gather(-1, index).squeeze(-1).abs()
    valid = (
        torch.isfinite(scale) & (scale > 0)
        & torch.isfinite(sorted_weight).all(-1) & (sorted_weight.sum(-1) > 0)
    )
    return torch.where(valid, scale, torch.ones_like(scale)), valid


def _scale_camera_vector(value, factor, batch_dim=0):
    shape = [1] * value.ndim
    shape[batch_dim] = factor.numel()
    return torch.cat((value[..., :3] * factor.reshape(shape), value[..., 3:]), dim=-1)


def _scale_pose(value, factor, batch_dim=0):
    shape = [1] * (value.ndim - 1)
    shape[batch_dim] = factor.numel()
    translation = value[..., :3, 3] * factor.reshape(shape)
    upper = torch.cat((value[..., :3, :3], translation[..., None]), dim=-1)
    return torch.cat((upper, value[..., 3:4, :]), dim=-2)


class SharedPointScale:
    def __init__(
        self,
        align_resolution=4096,
        point_space="camera",
        camera_param_convention="w2c",
        detach_factor=False,
    ):
        self.detach_factor = bool(detach_factor)
        self.align_resolution = int(align_resolution)
        if self.align_resolution <= 0:
            raise ValueError("shared point scale align_resolution must be positive")
        self.point_space = str(point_space).lower()
        if self.point_space not in ("camera", "world"):
            raise ValueError(
                "shared point scale point_space must be 'camera' or 'world'"
            )
        from wm_common.utils.camera import validate_camera_pose_convention
        self.camera_param_convention = validate_camera_pose_convention(
            camera_param_convention
        )

    def __call__(self, preds, gts, *, group=None):
        if preds.get("camera_params") is None or preds.get("depth") is None:
            raise ValueError("shared point scale requires full-clip camera and depth outputs")
        if preds.get("_shared_point_scale_applied", False):
            raise ValueError("shared point scale must only be applied once")
        if gts.get("camera_only") is not None and torch.as_tensor(gts["camera_only"]).any():
            raise ValueError("shared point scale has no camera-only fallback; provide valid depth geometry")
        with torch.autocast(device_type=preds["depth"].device.type, enabled=False):
            return self._align(preds, gts, group)

    def _align(self, preds, gts, group):
        batch, frames = gts["depthmap"].shape[:2]
        shard = preds.get("_dpt_frame_shard")
        size, rank, start, end = 1, 0, 0, frames
        if shard is not None:
            if group is None or not dist.is_initialized():
                raise ValueError("frame-sharded shared scale requires the DPT process group")
            size, rank = dist.get_world_size(group), dist.get_rank(group)
            start, end = int(shard["start"]), int(shard["end"])
            base, remainder = divmod(frames, size)
            expected_start = rank * base + min(rank, remainder)
            expected_end = expected_start + base + (rank < remainder)
            if (
                int(shard["total"]) != frames
                or int(shard["batch_size"]) != batch
                or int(shard["sequence_length"]) != frames
                or int(shard["group_size"]) != size
                or (start, end) != (expected_start, expected_end)
                or int(shard["count"]) != end - start
            ):
                raise ValueError("shared scale requires contiguous, rank-ordered DPT frame shards")
            depth = preds["_local_depth"].float()
            if preds.get("_dpt_sharded_camera_params") is None:
                raise ValueError("shared scale requires the DPT camera backward-reduction branch")
        else:
            # Replicated full outputs (including B>1) must not be all-reduced.
            group = None
            depth = preds["depth"].float()
        gt_depth = gts["depthmap"][:, start:end].float()
        if depth.shape != (*gt_depth.shape, 1):
            raise ValueError("shared scale depth shape does not match its GT frame range")
        intrinsics = gts["camera_intrs"][:, start:end].float()
        gt_c2w = gts.get("camera_poses")
        if self.point_space == "world":
            if not torch.is_tensor(gt_c2w):
                raise ValueError("world shared point scale requires GT camera_poses")
            gt_c2w = gt_c2w[:, start:end].float()
            if gt_c2w.shape != (batch, end - start, 4, 4):
                raise ValueError("world shared point scale GT camera_poses shape mismatch")

            camera_params = (
                preds["_dpt_sharded_camera_params"][:, start:end]
                if shard is not None
                else preds["camera_params"]
            ).float()
            if camera_params.shape[:2] != (batch, end - start):
                raise ValueError("world shared point scale camera_params shape mismatch")
            finite_pred_pose = torch.isfinite(camera_params[..., :7]).all(-1)
            quat_valid = camera_params[..., 3:7].norm(dim=-1) >= 1e-8
            valid_pred_pose = finite_pred_pose & quat_valid
            safe_camera_params = torch.nan_to_num(
                camera_params, nan=0.0, posinf=0.0, neginf=0.0
            ).clone()
            identity_pose = safe_camera_params.new_zeros(7)
            identity_pose[6] = 1
            safe_camera_params[..., :7] = torch.where(
                valid_pred_pose[..., None],
                safe_camera_params[..., :7],
                identity_pose,
            )
            from .camera import vec9_to_c2w_4x4
            pred_c2w, decoded_quat_valid = vec9_to_c2w_4x4(
                safe_camera_params,
                gt_depth.shape[-2:],
                convention=self.camera_param_convention,
            )
            valid_pred_pose = valid_pred_pose & decoded_quat_valid
        else:
            pred_c2w = None
        height, width = gt_depth.shape[-2:]
        # Constants only: no dense XYZ activation needs to be kept for backward.
        with torch.no_grad():
            finite_k = torch.isfinite(intrinsics).all(dim=(-1, -2))
            safe_k = torch.where(finite_k[..., None, None], intrinsics, torch.eye(3, device=depth.device))
            inv_k, info = torch.linalg.inv_ex(safe_k)
            valid_k = finite_k & (info == 0) & torch.isfinite(inv_k).all(dim=(-1, -2))
            inv_k = torch.where(valid_k[..., None, None], inv_k, torch.eye(3, device=depth.device))
            y, x = torch.meshgrid(
                torch.arange(height, device=depth.device, dtype=torch.float32),
                torch.arange(width, device=depth.device, dtype=torch.float32), indexing="ij",
            )
            pixels = torch.stack((x, y, torch.ones_like(x)), dim=-1)
            rays = torch.einsum("bsij,hwj->bshwi", inv_k, pixels)
            gt_mask = (
                gts["valid_mask"][:, start:end].bool()
                & valid_k[..., None, None]
                & torch.isfinite(gt_depth) & (gt_depth > 0)
            )
            if self.point_space == "world":
                valid_gt_pose = torch.isfinite(gt_c2w).all(dim=(-1, -2))
                gt_mask = gt_mask & valid_gt_pose[..., None, None]
            # Do not silently hide bad predictions by excluding their pixels.
            bad_depth_prediction = (
                gt_mask & ~torch.isfinite(depth[..., 0])
            ).flatten(1).any(-1).long()
            bad_pred_pose = depth.new_zeros(batch, dtype=torch.long)
            if self.point_space == "world":
                frame_has_geometry = gt_mask.flatten(2).any(-1)
                bad_pred_pose = (frame_has_geometry & ~valid_pred_pose).any(-1).long()
            if group is not None:
                dist.all_reduce(
                    bad_depth_prediction, op=dist.ReduceOp.MAX, group=group
                )
                if self.point_space == "world":
                    dist.all_reduce(bad_pred_pose, op=dist.ReduceOp.MAX, group=group)
            bad_prediction = torch.maximum(bad_depth_prediction, bad_pred_pose)
            mask = gt_mask & torch.isfinite(depth[..., 0])
            if self.point_space == "world":
                mask = mask & valid_pred_pose[..., None, None]
            local_count = mask.sum(dim=(1, 2, 3))
            if group is None:
                counts = local_count[None]
            else:
                gathered = [torch.empty_like(local_count) for _ in range(size)]
                dist.all_gather(gathered, local_count, group=group)
                counts = torch.stack(gathered)
            count = counts.sum(0)
        safe_depth = torch.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        pred_cam_points = rays * safe_depth
        if self.point_space == "world":
            pred_R = pred_c2w[..., :3, :3]
            pred_t = pred_c2w[..., :3, 3]
            pred_scale_points = (
                torch.einsum("bsij,bshwj->bshwi", pred_R, pred_cam_points)
                + pred_t[..., None, None, :]
            )
            distances = pred_scale_points.norm(dim=-1)
        else:
            pred_scale_points = pred_cam_points
            distances = safe_depth[..., 0].abs() * rays.norm(dim=-1)
        local_sum = torch.where(mask, distances, 0.0).sum(dim=(1, 2, 3), dtype=torch.float64)
        total_sum = _FrameSum.apply(local_sum, group) if group is not None else local_sum
        raw_norm = (total_sum / count.clamp_min(1)).float()
        norm_valid = torch.isfinite(raw_norm) & (raw_norm > 1e-8) & (count > 0)
        norm = torch.where(norm_valid, raw_norm, torch.ones_like(raw_norm))

        # Exact global nearest resampling in flattened valid-point order.
        # Each rank contributes only the selected points it owns (<=4096);
        # reduction communicates B*4096*7 floats, never full depth/XYZ maps.
        with torch.no_grad():
            gt_clean = torch.nan_to_num(gt_depth, nan=0.0, posinf=0.0, neginf=0.0)
            positive_z = gt_clean.clamp_min(1e-6)
            mean_z = (positive_z * mask).sum((-2, -1), keepdim=True) / mask.sum(
                (-2, -1), keepdim=True
            ).clamp_min(1)
            weight = positive_z.clamp_min(0.1 * mean_z).reciprocal()
            samples = depth.new_zeros(batch, self.align_resolution, 7)
            for bi in range(batch):
                n = int(count[bi])
                lo = int(counts[:rank, bi].sum())
                hi = lo + int(local_count[bi])
                positions = torch.arange(self.align_resolution, device=depth.device)
                indices = torch.div(positions * n, self.align_resolution, rounding_mode="floor")
                owned = (indices >= lo) & (indices < hi)
                valid_indices = mask[bi].flatten().nonzero().flatten()
                chosen = valid_indices[indices[owned] - lo]
                r = rays[bi].reshape(-1, 3)[chosen]
                pred_points = r * safe_depth[bi].flatten()[chosen, None]
                gt_points = r * gt_clean[bi].flatten()[chosen, None]
                if self.point_space == "world":
                    frame_indices = torch.div(
                        chosen, height * width, rounding_mode="floor"
                    )
                    pred_points = torch.einsum(
                        "nij,nj->ni", pred_c2w[bi, frame_indices, :3, :3], pred_points
                    ) + pred_c2w[bi, frame_indices, :3, 3]
                    gt_points = torch.einsum(
                        "nij,nj->ni", gt_c2w[bi, frame_indices, :3, :3], gt_points
                    ) + gt_c2w[bi, frame_indices, :3, 3]
                samples[bi, owned, :3] = pred_points / norm[bi].detach()
                samples[bi, owned, 3:6] = gt_points
                samples[bi, owned, 6] = weight[bi].flatten()[chosen]
            if group is not None:
                dist.all_reduce(samples, group=group)
            beta, solver_valid = weighted_l1_scale(samples[..., :3], samples[..., 3:6], samples[..., 6])
            valid = norm_valid & solver_valid & (bad_prediction == 0)

        # Dense losses have partial per-rank gradients; camera loss is replicated.
        # _FrameSum.backward sums both. Average the replicated camera contribution
        # so it is not counted `size` times. The model already compensates local
        # DPT output gradients by `size`; do not compensate them a second time.
        factor_dense = torch.where(valid, beta / norm, torch.ones_like(norm))
        if self.detach_factor:
            factor_dense = factor_dense.detach()
        factor_camera = scale_grad_backward(factor_dense, 1.0 / size) if group is not None else factor_dense
        aligned = dict(preds)
        aligned["depth"] = safe_depth * factor_dense[:, None, None, None, None]
        if shard is not None:
            aligned["_local_depth"] = aligned["depth"]
        for key, batch_dim in (
            ("camera_params", 0), ("extra_camera_params", 1),
            ("absolute_seed_camera_params", 0), ("extra_absolute_seed_camera_params", 1),
        ):
            if torch.is_tensor(preds.get(key)):
                aligned[key] = _scale_camera_vector(preds[key], factor_camera, batch_dim)
        for key in ("camera_poses", "relative_camera_poses"):
            if torch.is_tensor(preds.get(key)):
                aligned[key] = _scale_pose(preds[key], factor_camera)
        if torch.is_tensor(preds.get("_dpt_sharded_camera_params")):
            aligned["_dpt_sharded_camera_params"] = _scale_camera_vector(
                preds["_dpt_sharded_camera_params"], factor_dense
            )
        for key, value in preds.items():
            if key.startswith("depth_aux_l") and not key.endswith("_conf") and torch.is_tensor(value):
                aligned[key] = value * factor_dense[:, None, None, None, None]
        if torch.is_tensor(preds.get("_dpt_sharded_extra_camera_params")):
            aligned["_dpt_sharded_extra_camera_params"] = _scale_camera_vector(
                preds["_dpt_sharded_extra_camera_params"], factor_dense, 1,
            )
        if torch.is_tensor(preds.get("camera_params_d2pcd")):
            raise ValueError("shared point scale does not support per-frame loss/backward")
        aligned["_shared_point_scale_applied"] = True
        # No camera-derived fallback for unsupported/invalid geometry. Reuse the
        # container's existing bad-case skip and expose the invalid fraction.
        targets = dict(gts)
        old_bad = gts.get("bad_case")
        bad = ~valid
        if torch.is_tensor(old_bad):
            old_bad = old_bad.expand(batch) if old_bad.ndim == 0 else old_bad.reshape(batch, -1).any(-1)
            bad = bad | old_bad
        elif old_bad is not None:
            bad = bad | bool(old_bad)
        targets["bad_case"] = bad
        details = {
            "shared_scale_pred_norm": norm.detach().mean(),
            "shared_scale_beta": beta.detach().mean(),
            "shared_scale_applied": factor_dense.detach().mean(),
            "shared_scale_applied_min": factor_dense.detach().min(),
            "shared_scale_applied_max": factor_dense.detach().max(),
            "shared_scale_valid_fraction": valid.float().mean(),
            "shared_scale_valid_points": count.float().mean(),
            "shared_scale_nonfinite_pred_fraction": bad_depth_prediction.float().mean(),
            "shared_scale_invalid_pred_pose_fraction": bad_pred_pose.float().mean(),
        }
        return aligned, targets, details
