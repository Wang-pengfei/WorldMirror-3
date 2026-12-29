"""Scale already aligned dense RGB-D geometry. No camera realignment or recropping."""
import torch

from .config import Scale


def scene_scale(points, valid, frames="all"):
    """Mean FP32 point distance, accumulated in FP64 and rounded once per scene."""
    stop = None if frames == "all" else frames
    mask = valid[:, :stop]
    distances = points[:, :stop].norm(dim=-1).masked_fill(~mask, 0)
    count = mask.sum((1, 2, 3))
    scale = (distances.sum((1, 2, 3), dtype=torch.float64) / count.clamp_min(1)).float()
    if not (torch.isfinite(scale) & (scale > 0)).all():
        raise ValueError("No usable scale in the selected frames")
    return scale


def normalize_geometry(batch, policy: Scale):
    """Return a new mapping, with one scale and bad-case flag per scene.

    Input points and camera translations must share the depth unit. Unchanged
    fields are shared with the caller. A previous normalization is never implicit.
    """
    if "norm_factor" in batch:
        raise ValueError("Input already has a scene scale")
    if policy.method == "none":
        return dict(batch)
    points, valid = batch["pts3d"], batch["valid_mask"]
    if points.ndim != 5 or points.shape[-1] != 3 or points.shape[:-1] != valid.shape:
        raise ValueError("Expected dense points [B,V,H,W,3] and matching masks")
    if valid.dtype != torch.bool or points.dtype != torch.float32:
        raise ValueError("Expected float32 points and boolean valid_mask")
    if batch["depthmap"].shape != valid.shape or batch["camera_poses"].shape != (*valid.shape[:2], 4, 4):
        raise ValueError("Inconsistent depth or pose dimensions")
    scale = scene_scale(points, valid, policy.frames)
    poses = batch["camera_poses"].clone()
    poses[..., :3, 3] /= scale[:, None, None]
    result = dict(batch, camera_poses=poses, norm_factor=scale,
                  depthmap=batch["depthmap"] / scale[:, None, None, None],
                  pts3d=points / scale[:, None, None, None, None])
    bad = torch.zeros_like(scale, dtype=torch.bool)
    if "bad_case" in batch:
        previous = batch["bad_case"]
        if previous.shape != bad.shape or previous.dtype != torch.bool:
            raise ValueError("Expected one boolean bad_case flag per scene")
        bad = previous
    result["bad_case"] = bad
    return result


def scale_aligned_batch(batch, frames="all"):
    """Scale freshly assembled metric clips in place, without reprojecting them."""
    scale = scene_scale(batch["pts3d"], batch["valid_mask"].bool(), frames=frames)
    batch["pts3d"] /= scale[:, None, None, None, None]
    batch["depthmap"] /= scale[:, None, None, None]
    batch["camera_poses"][..., :3, 3] /= scale[:, None, None]
    return batch
