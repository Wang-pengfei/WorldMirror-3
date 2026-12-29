"""Multi-view visibility filtering of the exported point cloud.

Runs after voxel compression and the point cap. Depth, cameras and the sky/edge
filter mask are left unchanged. Votes come from two reference groups (frames
0, 4, 8, ... and 2, 6, 10, ...) without any per-scene exclusions.
"""
import time
from numbers import Real
import numpy as np
import torch


def normalize_conflict_ratio(value):
    """Require a positive finite ratio; smaller values remove more points."""
    if isinstance(value, bool) or not isinstance(value, Real) or (not np.isfinite(value)) or (value <= 0):
        raise ValueError('visibility_conflict_ratio must be a positive finite number')
    return float(value)


def filter_points_by_visibility(points, colors, raw, filter_mask, device='cuda:0', conflict_ratio=1.0):
    """Remove points that lie in free space observed by other views.

    Args:
        points: (N, 3) float32 world points.
        colors: (N, 3) uint8 point colors.
        raw: Unfiltered per-frame ``depth`` (S, H, W), ``c2w`` (S, 4, 4),
            ``K`` (S, 3, 3) and ``rgb`` (S, H, W, 3).
        filter_mask: (S, H, W) bool sky/edge mask used for reference pixels.
        conflict_ratio: A point is removed when verified conflicts exceed
            ``conflict_ratio`` times its supporting votes.

    Returns:
        ``(keep, timings)`` where ``keep`` is an (N,) bool array.
    """
    conflict_ratio = normalize_conflict_ratio(conflict_ratio)
    if points.ndim != 2 or points.shape[1] != 3 or colors.shape != points.shape:
        raise ValueError('Visibility requires matching Nx3 points and colors')
    if not np.isfinite(points).all():
        raise ValueError('Visibility received nonfinite point coordinates')
    n, h, w = raw['depth'].shape
    if filter_mask.shape != (n, h, w) or filter_mask.dtype != bool:
        raise ValueError('Visibility reference mask must match depth and be boolean')
    if raw['c2w'].shape != (n, 4, 4) or raw['K'].shape != (n, 3, 3) or raw['rgb'].shape != (n, h, w, 3):
        raise ValueError('Visibility depth, cameras and RGB shapes disagree')
    if not np.isfinite(raw['c2w']).all() or not np.isfinite(raw['K']).all():
        raise ValueError('Visibility requires finite cameras')
    if (raw['K'][:, 0, 0] <= 0).any() or (raw['K'][:, 1, 1] <= 0).any():
        raise ValueError('Visibility requires positive focal lengths')
    reference_groups = [list(range(phase, n, 4)) for phase in (0, 2)]
    if len(points) == 0 or sum(map(len, reference_groups)) < 3:
        return (np.ones(len(points), bool), {'visibility_filter': 0.0, 'visibility_removed_points': 0})
    device = torch.device(device)
    if device.type != 'cuda':
        raise ValueError('Visibility filtering requires a CUDA device')
    from .visibility_references import verify_references
    from .visibility_scores import compute_visibility_votes
    with torch.cuda.device(device):
        start = time.perf_counter()
        trusted, _, validation = verify_references(raw, filter_mask, device=device)
        scores = [compute_visibility_votes(points, colors, raw, filter_mask, group,
                                           device=device, tolerance=0.03, trusted=trusted)
                  for group in reference_groups]
        first, second = (scores[0][0], scores[1][0])
        remove = (first['free'] >= 3) & (first['free'] > 2 * first['support'])
        conflicts = first['verified_free'].astype(np.int32) + second['verified_free']
        support = first['support'].astype(np.int32) + second['support']
        remove |= (conflicts >= 3) & (conflicts > conflict_ratio * support)
        return (~remove, {'visibility_filter': time.perf_counter() - start,
                          'visibility_reference_validation': validation['seconds'],
                          'visibility_score': sum((t['total_seconds'] for _, t in scores)),
                          'visibility_removed_points': int(remove.sum())})
