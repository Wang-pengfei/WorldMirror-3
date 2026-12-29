"""Validate reference pixels by depth agreement and round-trip reprojection.

Camera and depth confidence are not used.
"""
import time
import numpy as np
import torch


def _to_device(array, device):
    return torch.from_numpy(np.array(array, copy=True)).to(device)


@torch.no_grad()
def verify_references(raw, filter_mask, tolerance=.03, pixel_tolerance=2., min_support=2, device='cuda:0'):
    """Keep reference pixels confirmed by at least ``min_support`` nearby frames.

    A neighbor supports a pixel when its depth agrees within ``tolerance`` and the
    round-trip reprojection error is at most ``pixel_tolerance`` pixels.

    Returns:
        ``(verified, votes, stats)`` with (S, H, W) ``verified`` mask and vote counts.
    """
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    depth = _to_device(raw['depth'], device)
    c2w = _to_device(raw['c2w'], device)
    K = _to_device(raw['K'], device)
    valid = _to_device(filter_mask, device)
    n, h, w = depth.shape
    yy, xx = torch.meshgrid(torch.arange(h, device=device),
                            torch.arange(w, device=device), indexing='ij')
    x = xx.reshape(-1).float()
    y = yy.reshape(-1).float()
    votes = np.zeros((n, h, w), np.uint8)
    for f in range(n):
        z = depth[f].reshape(-1)
        cam = torch.stack([(x - K[f, 0, 2]) / K[f, 0, 0] * z,
                          (y - K[f, 1, 2]) / K[f, 1, 1] * z, z], -1)
        world = cam @ c2w[f, :3, :3].T + c2w[f, :3, 3]
        support = torch.zeros(h * w, device=device, dtype=torch.uint8)
        neighbors = [f + off for off in [-6, -4, -2, -1, 1, 2, 4, 6] if 0 <= f + off < n]
        for g in neighbors:
            p = (world - c2w[g, :3, 3]) @ c2w[g, :3, :3]
            zg = p[:, 2]
            u = K[g, 0, 0] * p[:, 0] / zg.clamp_min(1e-8) + K[g, 0, 2]
            v = K[g, 1, 1] * p[:, 1] / zg.clamp_min(1e-8) + K[g, 1, 2]
            inside = (zg > .02) & (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
            xi = u.floor().long().clamp(0, w - 2)
            yi = v.floor().long().clamp(0, h - 2)
            a = u - xi
            b = v - yi
            ref = (depth[g, yi, xi] * (1 - a) + depth[g, yi, xi + 1] * a) * (1 - b) + \
                (depth[g, yi + 1, xi] * (1 - a) + depth[g, yi + 1, xi + 1] * a) * b
            good = inside & valid[g, yi, xi] & valid[g, yi, xi + 1] & valid[g, yi +
                                                                            1, xi] & valid[g, yi + 1, xi + 1] & torch.isfinite(ref) & (ref > 0)
            relative = (ref - zg).abs() / torch.maximum(ref, zg).clamp_min(1e-8)
            other = torch.stack([(u - K[g, 0, 2]) / K[g, 0, 0] * ref,
                                (v - K[g, 1, 2]) / K[g, 1, 1] * ref, ref], -1)
            back = (other @ c2w[g, :3, :3].T + c2w[g, :3, 3] -
                    c2w[f, :3, 3]) @ c2w[f, :3, :3]
            bx = K[f, 0, 0] * back[:, 0] / back[:, 2].clamp_min(1e-8) + K[f, 0, 2]
            by = K[f, 1, 1] * back[:, 1] / back[:, 2].clamp_min(1e-8) + K[f, 1, 2]
            support += good & (relative <= tolerance) & ((bx - x).square() +
                                                         (by - y).square() <= pixel_tolerance**2)
        votes[f] = support.reshape(h, w).cpu().numpy()
    verified = filter_mask & (votes >= min_support)
    torch.cuda.synchronize(device)
    return verified, votes, {'seconds': time.perf_counter() - start, 'depth_tolerance': tolerance,
                             'pixel_roundtrip_tolerance': pixel_tolerance, 'min_support': min_support,
                             'reference_pixels': int(filter_mask.sum()), 'verified_pixels': int(verified.sum())}
