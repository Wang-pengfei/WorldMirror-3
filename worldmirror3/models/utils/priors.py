"""Prior normalization helpers for optional camera-pose and depth conditioning."""
import torch


def normalize_poses(extrinsics: torch.Tensor, padding: float = 0.1, return_stats: bool = False):
    """Normalize camera translation centers to the unit cube ``[0, 1]^3`` per batch item.

    Args:
        extrinsics: Camera-to-world or world-to-camera ``[B, S, 3, 4]`` matrices.
        padding: Margin inside ``[0, 1]`` to avoid boundary clipping.
        return_stats: If True, also return ``{'scale_factors', 'translation_vectors'}``.
    """
    B, S, _, _ = extrinsics.shape
    device = extrinsics.device
    extrinsics = torch.nan_to_num(extrinsics, nan=0.0, posinf=1e6, neginf=-1e6)
    normalized = extrinsics.clone()

    stats = None
    if return_stats:
        stats = {
            'scale_factors': torch.zeros(B, device=device),
            'translation_vectors': torch.zeros(B, 3, device=device),
        }

    for b in range(B):
        positions = extrinsics[b, :, :3, 3]
        valid_mask = torch.isfinite(positions).all(dim=1)
        if not valid_mask.any():
            normalized[b, :, :3, 3] = 0.5
            if stats is not None:
                stats['scale_factors'][b] = 1.0
                stats['translation_vectors'][b] = 0.0
            continue

        valid_positions = positions[valid_mask]
        if valid_positions.shape[0] > 10:
            min_pos = torch.quantile(valid_positions.float(), 0.05, dim=0).to(valid_positions.dtype)
            max_pos = torch.quantile(valid_positions.float(), 0.95, dim=0).to(valid_positions.dtype)
        else:
            min_pos = valid_positions.amin(dim=0)
            max_pos = valid_positions.amax(dim=0)

        eps = torch.maximum(torch.tensor(1e-6, device=device, dtype=positions.dtype), max_pos.abs() * 1e-6)
        pos_range = torch.maximum(max_pos - min_pos, eps)
        scale_factor = pos_range.max().clamp(min=1e-6, max=1e6)
        center = 0.5 * (min_pos + max_pos)
        actual_scale = scale_factor / (1.0 - 2.0 * padding)
        norm_pos = ((positions - center) / actual_scale + 0.5).clamp(0.0, 1.0)
        norm_pos[~valid_mask] = 0.5
        normalized[b, :, :3, 3] = norm_pos

        if stats is not None:
            stats['scale_factors'][b] = actual_scale
            stats['translation_vectors'][b] = center

    if return_stats:
        return normalized, stats
    return normalized


def normalize_depth(depth: torch.Tensor, eps: float = 1e-6, min_percentile: float = 1.0, max_percentile: float = 99.0):
    """Normalize per-frame depth maps ``[B, S, H, W]`` to ``[0, 1]`` using percentiles."""
    B, S, H, W = depth.shape
    flat = torch.nan_to_num(depth.reshape(B * S, H, W), nan=0.0, posinf=1e6, neginf=0.0)
    out = []
    for i in range(flat.shape[0]):
        img = flat[i]
        vals = img[img > 0]
        if vals.numel() == 0:
            vals = img.reshape(-1)
        if vals.numel() > 100:
            lo = torch.quantile(vals.float(), min_percentile / 100.0).to(img.dtype)
            hi = torch.quantile(vals.float(), max_percentile / 100.0).to(img.dtype)
        else:
            lo, hi = vals.min(), vals.max()
        scale = (hi - lo).clamp(min=eps)
        out.append(((img - lo) / scale).clamp(0.0, 1.0))
    return torch.stack(out, dim=0).reshape(B, S, H, W)
