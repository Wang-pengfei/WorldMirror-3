"""Dense depth, surface-normal consistency, unprojected 3D, and low-res probe depth loss."""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .camera import vec9_to_c2w_4x4
from .utils import Depth2Normal, check_and_fix_inf_nan, dataset_keep_mask, filter_by_quantile, regression_loss


def _prediction_map(preds, key):
    """Normalize a scalar depth or confidence grid to [B,S,H,W]."""
    value = preds.get(key)
    if value is None:
        raise KeyError(f"Missing prediction: {key}")
    if value.ndim == 5 and value.shape[-1] == 1:
        value = value[..., 0]
    if value.ndim != 4:
        raise ValueError(f"{key} must be [B,S,H,W] or [B,S,H,W,1], got {tuple(value.shape)}")
    return value.float()


def _downsample_gt_depth(
    gt_depth: torch.Tensor,
    valid_mask: torch.Tensor,
    target_hw: Tuple[int, int],
    min_valid_ratio: float = 0.25,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mask-aware area downsampling of full-res GT depth to patch-probe resolution."""
    b, s, h, w = gt_depth.shape
    th, tw = target_hw
    if (h, w) == (th, tw):
        return gt_depth, valid_mask

    v_f = valid_mask.float().reshape(b * s, 1, h, w)
    d_valid = (gt_depth * valid_mask.float()).reshape(b * s, 1, h, w)
    sum_d = F.adaptive_avg_pool2d(d_valid, (th, tw))
    mean_v = F.adaptive_avg_pool2d(v_f, (th, tw))
    new_valid = mean_v >= min_valid_ratio
    new_depth = sum_d / mean_v.clamp(min=1e-6)
    return new_depth.reshape(b, s, th, tw), new_valid.reshape(b, s, th, tw)


def _scale_intrinsics(intr: torch.Tensor, src_hw: Tuple[int, int], dst_hw: Tuple[int, int]) -> torch.Tensor:
    """Map pixel centers between grids: x_low + .5 = sx * (x_full + .5)."""
    sh, sw = src_hw
    dh, dw = dst_hw
    if (sh, sw) == (dh, dw):
        return intr
    k = intr.clone()
    k[..., 0, 0] = intr[..., 0, 0] * (dw / sw)
    k[..., 0, 2] = (intr[..., 0, 2] + 0.5) * (dw / sw) - 0.5
    k[..., 1, 1] = intr[..., 1, 1] * (dh / sh)
    k[..., 1, 2] = (intr[..., 1, 2] + 0.5) * (dh / sh) - 0.5
    return k


def _unproject_world(depth, intrinsics, c2w):
    """Unproject z-depth [B,S,H,W] on the specified pinhole grid."""
    b, s, h, w = depth.shape
    y, x = torch.meshgrid(
        torch.arange(h, device=depth.device, dtype=torch.float32),
        torch.arange(w, device=depth.device, dtype=torch.float32),
        indexing="ij",
    )
    pixels = torch.stack((x, y, torch.ones_like(x)), dim=-1).expand(b, s, h, w, 3)
    rays = torch.einsum("bsij,bshwj->bshwi", torch.linalg.inv(intrinsics.float()), pixels)
    camera_points = rays * depth.float().unsqueeze(-1)
    c2w = c2w.float()
    rotation = c2w[..., :3, :3]
    translation = c2w[..., :3, 3]
    return torch.einsum("bsij,bshwj->bshwi", rotation, camera_points) + translation[:, :, None, None, :]


class DepthLoss(nn.Module):
    """Confidence-weighted depth + multi-scale gradient + normal + unprojected 3D loss.

    Works identically for both the full-resolution DPT head (``depth`` / ``depth_conf``)
    and the 1/16 routing depth probes (``depth_aux_l16`` / ``depth_aux_l20`` with
    ``gt_downsample_to_pred=True``).
    """

    def __init__(
        self,
        pred_depth_key: str = "depth",
        pred_conf_key: str = "depth_conf",
        pred_camera_params_key: str = "camera_params",
        pred_camera_params_index: int | None = None,
        loss_suffix: str = "",
        gamma: float = 1.0,
        alpha: float = 0.2,
        gradient_loss_fn: str | None = "grad",
        valid_range: float = 0.98,
        loss_type: str = "L2",
        depth2normal_loss: bool = True,
        depth2normal_weight: float = 1.0,
        depth2pcd_enabled: bool = True,
        depth2pcd_weight: float = 1.0,
        gt_downsample_to_pred: bool = False,
        gt_downsample_min_valid: float = 0.25,
        ignore_datasets: Sequence[str] = (),
        depth2normal_ignore_datasets: Sequence[str] = (),
    ) -> None:
        super().__init__()
        self.pred_depth_key = pred_depth_key
        self.pred_conf_key = pred_conf_key
        self.pred_camera_params_key = pred_camera_params_key
        if pred_camera_params_index is not None and pred_camera_params_index < 0:
            raise ValueError("pred_camera_params_index must be non-negative")
        self.pred_camera_params_index = pred_camera_params_index
        self.loss_suffix = loss_suffix
        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self.gradient_loss_fn = gradient_loss_fn
        self.valid_range = float(valid_range)
        self.loss_type = loss_type
        self.depth2normal_loss = bool(depth2normal_loss)
        self.depth2normal_weight = float(depth2normal_weight)
        self.depth2pcd_enabled = bool(depth2pcd_enabled)
        self.depth2pcd_weight = float(depth2pcd_weight)
        self.gt_downsample_to_pred = bool(gt_downsample_to_pred)
        self.gt_downsample_min_valid = float(gt_downsample_min_valid)
        self.ignore_datasets = ignore_datasets
        self.depth2normal_ignore_datasets = depth2normal_ignore_datasets
        self.depth2normal = Depth2Normal()

    def _normal_loss(self, depth, batch, keep):
        """Angular error against supplied camera-space normals on the full image."""
        normals = batch.get("normals")
        if normals is None:
            return depth.new_zeros(())
        b, s, h, w = depth.shape
        mask = batch["valid_mask"].bool()
        enhanced = batch.get("valid_mask_from_enhanced_normal")
        if enhanced is not None:
            # A sample with no enhanced annotations uses its ordinary depth mask.
            use_enhanced = enhanced.flatten(1).any(dim=1)
            mask = torch.where(use_enhanced[:, None, None, None], enhanced.bool(), mask)
        if self.depth2normal_ignore_datasets:
            keep = keep & dataset_keep_mask(batch.get("dataset"), self.depth2normal_ignore_datasets, b, depth.device)
        mask = mask & keep[:, None, None, None]
        if not mask.any():
            return depth.new_zeros(())
        pred_normals, normal_mask = self.depth2normal(
            depth.reshape(b * s, h, w), batch["camera_intrs"].reshape(b * s, 3, 3), mask.reshape(b * s, h, w)
        )
        valid = mask.reshape(b * s, h, w) & normal_mask[:, 0]
        pred = pred_normals.permute(0, 2, 3, 1)[valid]
        gt = normals.reshape(b * s, h, w, 3).float()[valid]
        cosine = torch.cosine_similarity(pred, gt, dim=-1)
        stable = cosine[(cosine.detach() < 0.999) & (cosine.detach() > -0.999)]
        if stable.numel() < 10:
            return depth.new_zeros(())
        angle = check_and_fix_inf_nan(torch.acos(stable), "loss_depth2normal")
        return angle.mean() * self.depth2normal_weight

    def _camera_params(self, preds):
        camera = preds.get(self.pred_camera_params_key)
        if camera is None:
            raise KeyError(f"Missing prediction: {self.pred_camera_params_key}")
        index = self.pred_camera_params_index
        if index is not None:
            if camera.ndim != 4:
                raise ValueError(f"{self.pred_camera_params_key} must be [L,B,S,9]")
            if index >= len(camera):
                raise IndexError(f"{self.pred_camera_params_key} has no layer at index {index}")
            camera = camera[index]
        return camera.float()

    def _point_loss(self, depth, conf, camera, batch, valid):
        """Joint pose/depth supervision with GT intrinsics on the prediction grid."""
        full_hw = batch["depthmap"].shape[-2:]
        target_hw = depth.shape[-2:]
        if target_hw == full_hw and batch.get("pts3d") is None:
            return depth.new_zeros(())
        intr = _scale_intrinsics(batch["camera_intrs"], full_hw, target_hw)
        gt_c2w = batch["camera_poses"]
        pred_c2w, _ = vec9_to_c2w_4x4(camera, full_hw, fallback=gt_c2w)
        with torch.autocast(device_type=depth.device.type, enabled=False):
            pred_points = _unproject_world(depth, intr, pred_c2w)
            if target_hw == full_hw:
                gt_points = batch["pts3d"].float()
            else:
                # Pool raw GT z-depth, not world points or the clipped regression target.
                gt_depth, _ = _downsample_gt_depth(
                    batch["depthmap"].float(), batch["valid_mask"], target_hw, self.gt_downsample_min_valid
                )
                gt_points = _unproject_world(gt_depth, intr, gt_c2w)

        diff = pred_points - check_and_fix_inf_nan(gt_points, "gt_pts3d")
        error = torch.norm(diff, dim=-1) if self.loss_type == "L2" else diff.abs().sum(dim=-1)
        error = check_and_fix_inf_nan(error, "loss_depth2pcd")[valid]
        c = conf[valid]
        values = self.gamma * error * c - self.alpha * torch.log(c.clamp_min(1e-6))
        values = check_and_fix_inf_nan(values, "loss_depth2pcd_conf")
        return filter_by_quantile(values, self.valid_range).mean() * self.depth2pcd_weight

    def forward(
        self,
        preds: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        pred_depth = _prediction_map(preds, self.pred_depth_key)
        pred_conf = _prediction_map(preds, self.pred_conf_key)
        if pred_conf.shape != pred_depth.shape:
            raise ValueError(f"{self.pred_conf_key} must match the grid of {self.pred_depth_key}")
        camera = self._camera_params(preds) if self.depth2pcd_enabled else None
        gt_depth = check_and_fix_inf_nan(batch["depthmap"].float(), "gt_depth")
        valid_mask = batch["valid_mask"].bool()
        if self.gt_downsample_to_pred:
            gt_depth, valid_mask = _downsample_gt_depth(
                gt_depth, valid_mask, pred_depth.shape[-2:], self.gt_downsample_min_valid
            )
        if pred_depth.shape != gt_depth.shape:
            raise ValueError(f"{self.pred_depth_key} has shape {pred_depth.shape}, expected {gt_depth.shape}")

        keep = dataset_keep_mask(batch.get("dataset"), self.ignore_datasets, len(pred_depth), pred_depth.device)
        if self.ignore_datasets:
            ignored = ~keep[:, None, None, None]
            valid_mask = valid_mask & ~ignored
            pred_depth = pred_depth.masked_fill(ignored, 0)
            pred_conf = pred_conf.masked_fill(ignored, 0)
            gt_depth = gt_depth.masked_fill(ignored, 0)

        loss_pcd = pred_depth.new_zeros(())
        if valid_mask.sum() < 100:
            loss_conf = loss_reg = loss_grad = (pred_depth * 0).mean()
        else:
            loss_conf, loss_grad, loss_reg = regression_loss(
                pred_depth.unsqueeze(-1), gt_depth.unsqueeze(-1), valid_mask, conf=pred_conf,
                gradient_loss_fn=self.gradient_loss_fn, gamma=self.gamma, alpha=self.alpha,
                valid_range=self.valid_range, loss_type=self.loss_type,
            )
            if camera is not None:
                loss_pcd = self._point_loss(pred_depth, pred_conf, camera, batch, valid_mask)

        # Enhanced normals have an independent mask and a smaller validity threshold.
        loss_norm = self._normal_loss(pred_depth, batch, keep) if self.depth2normal_loss else pred_depth.new_zeros(())
        total = loss_conf + loss_reg + loss_grad + loss_norm + loss_pcd
        tag = f"loss_depth{self.loss_suffix}"
        return total, {
            tag: total.detach(),
            f"{tag}_conf": loss_conf.detach(),
            f"{tag}_grad": loss_grad.detach(),
            f"{tag}_reg": loss_reg.detach(),
            f"{tag}_d2n": loss_norm.detach(),
            f"{tag}_pcd": loss_pcd.detach(),
        }
