"""Multi-layer camera pose loss (primary + intermediate routing layers)."""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from wm_common.utils.camera import camera_params_to_vector, vector_to_camera_matrices
from wm_common.utils.camera import closed_form_inverse_se3
from .utils import check_and_fix_inf_nan, dataset_keep_mask

_QUAT_NORM_MIN = 1e-4


def vec9_to_c2w_4x4(
    camera_params: torch.Tensor,
    image_hw: Tuple[int, int],
    fallback: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Decode w2c vectors and flag frames reliable enough for pairwise supervision."""
    leading = camera_params.shape[:-1]
    flat = camera_params.reshape(-1, 9)
    norm = flat[..., 3:7].norm(dim=-1)
    # Avoid a division by zero in the quaternion decoder (including its backward).
    decodable = torch.isfinite(flat[..., :7]).all(dim=-1) & (norm > 0)
    flat = flat.masked_fill(~decodable[:, None], 1.0)

    ext_w2c, _ = vector_to_camera_matrices(flat, image_hw=image_hw, build_intr=False)
    pad = torch.zeros_like(ext_w2c[..., :1, :])
    pad[..., 0, 3] = 1.0
    w2c_4x4 = torch.cat([ext_w2c, pad], dim=-2)
    c2w = closed_form_inverse_se3(w2c_4x4)
    finite = decodable & torch.isfinite(c2w).all(dim=(-1, -2))
    if fallback is None:
        fallback = torch.eye(4, device=c2w.device, dtype=c2w.dtype)
    c2w = torch.where(finite.reshape(*leading, 1, 1), c2w.reshape(*leading, 4, 4), fallback)
    return c2w, (finite & (norm >= _QUAT_NORM_MIN)).reshape(leading)


def pairwise_relative_poses(poses_c2w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute all-pairs relative poses ``w2c_i @ c2w_j`` for ``i != j``."""
    b, s = poses_c2w.shape[:2]
    w2c = closed_form_inverse_se3(poses_c2w.reshape(-1, 4, 4)).reshape(b, s, 4, 4)
    rel = torch.matmul(w2c.unsqueeze(2), poses_c2w.unsqueeze(1))
    mask = ~torch.eye(s, dtype=torch.bool, device=poses_c2w.device)
    return rel[..., :3, 3][:, mask], rel[..., :3, :3][:, mask]


def rot_angular_error(r_pred: torch.Tensor, r_gt: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Geodesic rotation error in radians in ``[0, pi]``."""
    residual = torch.matmul(r_pred.transpose(-2, -1), r_gt)
    trace = torch.diagonal(residual, dim1=-2, dim2=-1).sum(-1)
    cosine = ((trace - 1.0) * 0.5).clamp(-1.0 + eps, 1.0 - eps)
    cosine = torch.where(torch.isnan(cosine), torch.zeros_like(cosine), cosine)
    return torch.acos(cosine)


class CameraLoss(nn.Module):
    """Absolute L1 + optional pairwise relative camera loss across final and routing layers.

    Supervises:
    - ``preds['camera_params']`` ``[B, S, 9]`` (final layer)
    - ``preds['extra_camera_params']`` ``[L_extra, B, S, 9]`` (intermediate routing layers)
    """

    def __init__(
        self,
        weight_t: float = 1.0,
        weight_r: float = 1.0,
        weight_fov: float = 0.5,
        extra_cam_weight: float = 1.0,
        enable_rel_pose: bool = False,
        weight_rel_trans: float = 10.0,
        weight_rel_rot: float = 0.1,
        huber_delta: float = 0.1,
        rel_pose_min_baseline: float = 1e-3,
        ignore_datasets: Sequence[str] = (),
        rel_pose_scale_mode: str = "none",
        rel_pose_scale_min: float = 0.1,
        rel_pose_scale_max: float = 10.0,
    ) -> None:
        super().__init__()
        if rel_pose_scale_mode not in ("none", "cam_dist_l2", "cam_dist_median"):
            raise ValueError(f"Unknown relative pose scale mode: {rel_pose_scale_mode}")
        self.weight_t = float(weight_t)
        self.weight_r = float(weight_r)
        self.weight_fov = float(weight_fov)
        self.extra_cam_weight = float(extra_cam_weight)
        self.enable_rel_pose = bool(enable_rel_pose)
        self.weight_rel_trans = float(weight_rel_trans)
        self.weight_rel_rot = float(weight_rel_rot)
        self.huber_delta = float(huber_delta)
        self.rel_pose_min_baseline = float(rel_pose_min_baseline)
        self.rel_pose_scale_mode = rel_pose_scale_mode
        self.rel_pose_scale_min = float(rel_pose_scale_min)
        self.rel_pose_scale_max = float(rel_pose_scale_max)
        self.ignore_datasets = ignore_datasets

    @torch.no_grad()
    def _relative_scale(self, pred_t, gt_t, weights):
        """Estimate one translation scale per sequence using only valid directed pairs."""
        pred = pred_t.norm(dim=-1).clamp_min(1e-6)
        gt = gt_t.norm(dim=-1).clamp_min(1e-6)
        valid = weights > 0
        ratios = (gt / pred).masked_fill(~valid, torch.inf).sort(dim=-1).values
        mid = ((valid.sum(dim=-1) - 1) // 2).clamp_min(0)
        median = ratios.gather(1, mid[:, None]).squeeze(1)
        scale = median
        if self.rel_pose_scale_mode == "cam_dist_l2":
            ls = (pred * gt * weights).sum(-1) / (pred.square() * weights).sum(-1).clamp_min(1e-6)
            ratio = ls / median.clamp_min(1e-6)
            use_median = (ratio > 5) | (ratio < 0.2) | ~torch.isfinite(ls)
            scale = torch.where(use_median, median, ls)
        scale = torch.where(torch.isfinite(scale) & (scale > 0), scale, 1.0)
        scale = scale.clamp(self.rel_pose_scale_min, self.rel_pose_scale_max)
        # A coincident pair is fine if another pair supplies a usable baseline.
        baseline = torch.minimum((pred * weights).amax(-1), (gt * weights).amax(-1))
        return scale[:, None, None], weights * (baseline >= self.rel_pose_min_baseline)[:, None]

    def _rel_loss(
        self,
        pred_cam: torch.Tensor,
        gt_c2w: torch.Tensor,
        image_hw: Tuple[int, int],
        valid_pose: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        zero = pred_cam.new_zeros(())
        s = pred_cam.shape[1]
        if s < 2:
            return zero, zero
        pred_c2w, valid_quat = vec9_to_c2w_4x4(pred_cam, image_hw)
        finite_gt = torch.isfinite(gt_c2w).all(dim=(-1, -2))
        valid = valid_pose & valid_quat & finite_gt
        off_diag = ~torch.eye(s, device=pred_cam.device, dtype=torch.bool)
        weights = (valid[:, :, None] & valid[:, None, :])[:, off_diag].to(pred_cam.dtype)
        if not weights.any():
            return zero, zero
        gt_c2w = torch.where(
            finite_gt[..., None, None], gt_c2w, torch.eye(4, device=gt_c2w.device, dtype=gt_c2w.dtype)
        )
        pred_rel_t, pred_rel_r = pairwise_relative_poses(pred_c2w)
        gt_rel_t, gt_rel_r = pairwise_relative_poses(gt_c2w)
        if self.rel_pose_scale_mode != "none":
            scale, weights = self._relative_scale(pred_rel_t, gt_rel_t, weights)
            pred_rel_t = pred_rel_t * scale
        trans = F.huber_loss(pred_rel_t, gt_rel_t, delta=self.huber_delta, reduction="none").mean(-1)
        rot = rot_angular_error(pred_rel_r, gt_rel_r)
        denom = weights.sum().clamp_min(1)
        loss_rt = (check_and_fix_inf_nan(trans, "rel_trans") * weights).sum() / denom
        loss_rr = (check_and_fix_inf_nan(rot, "rel_rot") * weights).sum() / denom
        return loss_rt, loss_rr

    def forward(
        self,
        preds: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        pred_cam = preds["camera_params"].float()
        imgs = batch["img"] if "img" in batch else batch["images"]
        b, s, _, h, w = imgs.shape
        gt_c2w = batch["camera_poses"].float()
        gt_intr = batch["camera_intrs"].float()

        # Pose needs sufficient geometry in this frame. Invalid focal lengths
        # suppress only FOV supervision, which has its own normalization.
        mask = batch["valid_mask"]
        if mask.ndim == 5:
            mask = mask.any(dim=2)
        keep = dataset_keep_mask(batch.get("dataset"), self.ignore_datasets, b, pred_cam.device)
        pose_valid = (mask.flatten(2).sum(-1) > 100).expand(b, s) & keep[:, None]
        fx, fy = gt_intr[..., 0, 0], gt_intr[..., 1, 1]
        fov_x = torch.rad2deg(2 * torch.atan(w * 0.5 / fx))
        fov_y = torch.rad2deg(2 * torch.atan(h * 0.5 / fy))
        fov_valid = (
            torch.isfinite(fx) & (fx > 0) & (fov_x >= 5) & (fov_x <= 130)
            & torch.isfinite(fy) & (fy > 0) & (fov_y >= 5) & (fov_y <= 130)
        )
        safe_intr = gt_intr.clone()
        safe_intr[..., 0, 0] = torch.where(fov_valid, fx, w * 0.5)
        safe_intr[..., 1, 1] = torch.where(fov_valid, fy, h * 0.5)
        gt_w2c = closed_form_inverse_se3(gt_c2w.reshape(-1, 4, 4)).reshape_as(gt_c2w)
        gt_cam = camera_params_to_vector(gt_w2c, safe_intr, image_hw=(h, w))
        pose_weight = pose_valid[..., None].to(pred_cam.dtype)
        fov_weight = (pose_valid & fov_valid)[..., None].to(pred_cam.dtype)
        pose_count = pose_weight.sum().clamp_min(1)
        fov_count = fov_weight.sum().clamp_min(1)
        zero = pred_cam.new_zeros(())

        def layer_loss(camera):
            safe = torch.where(torch.isfinite(camera), camera, gt_cam.detach())
            error = (safe - gt_cam).abs()
            t = (error[..., :3] * pose_weight).clamp(max=100).mean(-1).sum() / pose_count
            r = (error[..., 3:7] * pose_weight).mean(-1).sum() / pose_count
            fov = (error[..., 7:] * fov_weight).mean(-1).sum() / fov_count
            loss = self.weight_t * t + self.weight_r * r + self.weight_fov * fov
            rt = rr = zero
            if self.enable_rel_pose:
                rt, rr = self._rel_loss(camera, gt_c2w, (h, w), pose_valid)
                loss = loss + self.weight_rel_trans * rt + self.weight_rel_rot * rr
            return loss, t, r, fov, rt, rr

        loss_primary, loss_t, loss_r, loss_fov, rt, rr = layer_loss(pred_cam)
        loss_extra = zero
        extra_cams = preds.get("extra_camera_params")
        if extra_cams is not None:
            if extra_cams.ndim != 4 or extra_cams.shape[1:] != pred_cam.shape:
                raise ValueError("extra_camera_params must be [L, B, S, 9]")
            for layer_pred in extra_cams:
                loss_extra = loss_extra + layer_loss(layer_pred.float())[0]
            loss_extra = loss_extra / max(len(extra_cams), 1)

        total = loss_primary + self.extra_cam_weight * loss_extra
        logs = {
            "loss_cam": total,
            "loss_cam_t": loss_t,
            "loss_cam_r": loss_r,
            "loss_cam_fov": loss_fov,
            "loss_cam_extra": loss_extra,
            "loss_cam_rel": self.weight_rel_trans * rt + self.weight_rel_rot * rr,
        }
        if self.enable_rel_pose:
            logs.update(loss_rel_trans=rt, loss_rel_rot=rr)
        return total, {key: value.detach() for key, value in logs.items()}
