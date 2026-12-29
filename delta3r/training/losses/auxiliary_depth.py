"""Route patch-resolution auxiliary supervision through the existing DepthLoss."""

import torch
import torch.nn.functional as F

from .depth import DepthLoss


class AuxiliaryDepthLoss(DepthLoss):
    def __init__(self, layer_idx, camera_index, gt_downsample_min_valid=0.25, **kwargs):
        super().__init__(**kwargs)
        self.layer_idx = int(layer_idx)
        self.camera_index = int(camera_index)
        self.gt_downsample_min_valid = float(gt_downsample_min_valid)
        if self.layer_idx < 0 or self.camera_index < 0:
            raise ValueError("auxiliary layer and camera indices must be nonnegative")
        if not 0 < self.gt_downsample_min_valid <= 1:
            raise ValueError("gt_downsample_min_valid must be in (0, 1]")

    @staticmethod
    def _unproject(depth, intrinsics, poses):
        height, width = depth.shape[-2:]
        y, x = torch.meshgrid(
            torch.arange(height, device=depth.device, dtype=depth.dtype),
            torch.arange(width, device=depth.device, dtype=depth.dtype),
            indexing="ij",
        )
        pix = torch.stack((x, y, torch.ones_like(x)), dim=-1)
        rays = torch.einsum("bsij,hwj->bshwi", torch.linalg.inv(intrinsics), pix)
        points = rays * depth[..., None]
        return torch.einsum("bsij,bshwj->bshwi", poses[..., :3, :3], points) + poses[..., None, None, :3, 3]

    def compute_loss(self, preds, gts, dpt_sp_group=None):
        key = f"depth_aux_l{self.layer_idx}"
        if key not in preds or key + "_conf" not in preds:
            raise ValueError(f"Missing auxiliary depth prediction {key}")
        cameras = preds.get(
            "_dpt_sharded_extra_camera_params", preds.get("extra_camera_params"),
        )
        if cameras is None or cameras.ndim != 4 or self.camera_index >= cameras.shape[0]:
            raise ValueError("Missing or invalid paired extra_camera_params")
        routed = dict(preds)
        routed["depth"] = preds[key]
        routed["depth_conf"] = preds[key + "_conf"]
        routed["camera_params"] = cameras[self.camera_index]
        routed.pop("camera_params_d2pcd", None)
        if preds.get("_dpt_frame_shard") is not None:
            routed["_local_depth"] = routed["depth"]
            routed["_local_depth_conf"] = routed["depth_conf"]
            routed["_dpt_sharded_camera_params"] = routed["camera_params"]
        targets = dict(gts)
        batch, frames, height, width = gts["depthmap"].shape
        oh, ow = routed["depth"].shape[-3:-1]
        valid = gts["valid_mask"].bool() & torch.isfinite(gts["depthmap"]) & (gts["depthmap"] > 0)
        clean = torch.where(valid, gts["depthmap"], torch.zeros_like(gts["depthmap"]))
        mask = valid.reshape(batch * frames, 1, height, width).float()
        fraction = F.adaptive_avg_pool2d(mask, (oh, ow))
        pooled = F.adaptive_avg_pool2d(
            clean.reshape(batch * frames, 1, height, width).float(), (oh, ow),
        ) / fraction.clamp_min(1e-6)
        targets["depthmap"] = pooled.reshape(batch, frames, oh, ow)
        targets["valid_mask"] = (fraction >= self.gt_downsample_min_valid).reshape(batch, frames, oh, ow)
        intrinsics = gts["camera_intrs"].float().clone()
        sx, sy = ow / width, oh / height
        intrinsics[..., 0, 0] *= sx
        intrinsics[..., 1, 1] *= sy
        intrinsics[..., 0, 2] = (intrinsics[..., 0, 2] + 0.5) * sx - 0.5
        intrinsics[..., 1, 2] = (intrinsics[..., 1, 2] + 0.5) * sy - 0.5
        targets["camera_intrs"] = intrinsics
        targets["pts3d"] = self._unproject(
            targets["depthmap"], intrinsics, gts["camera_poses"].float(),
        )
        # The existing geometry loss uses image dimensions for its pixel grid.
        targets["img"] = gts["img"][..., :oh, :ow]
        loss, details = super().compute_loss(routed, targets, dpt_sp_group=dpt_sp_group)
        return loss, {f"{name}_aux_l{self.layer_idx}": value for name, value in details.items()}
