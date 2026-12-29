"""Export images, depth, confidence, cameras and the filtered point cloud."""
import time
import numpy as np
import torch
from worldmirror3.models.utils.geometry import depth_to_world_coords_points
from worldmirror3.runtime.images import load_rgb_image
from wm_common.utils.export import CLOUD_FORMATS, export_sequence

_CUDA_VOXEL_THRESHOLD = 8_000_000


def save_results(predictions, imgs, img_paths, outdir, config, filter_mask, device, *, timestamps=None):
    """Keep WM3 geometry filtering and delegate serialization to the common exporter."""
    from wm_common.utils.visibility import filter_points_by_visibility
    _, S, _, H, W = imgs.shape
    depth_cpu = predictions['depth'][0].detach().cpu()
    conf_cpu = predictions['depth_conf'][0].detach().cpu()
    cam_poses = predictions['camera_poses'][0].detach().cpu().float().numpy()
    cam_intrs = predictions['camera_intrs'][0].detach().cpu().float().numpy()
    timings = {}
    cloud = None
    points_before_visibility = 0
    if CLOUD_FORMATS.intersection(config.export_format):
        extrinsics = torch.linalg.inv(predictions['camera_poses'].float())[:, :, :3, :4]
        pts_np, cols_np = _compute_points_from_depth(predictions['depth'], imgs, extrinsics[0],
                                                     predictions['camera_intrs'][0].float(), S, H, W, filter_mask=filter_mask)
        t0 = time.perf_counter()
        pts_np, cols_np = _compress_points_voxel_then_sample(pts_np, cols_np,
                                                             config.max_points, config.voxel_size, device=device)
        timings['compress_points'] = time.perf_counter() - t0
        points_before_visibility = len(pts_np)
        if config.visibility_filter:
            raw = {'depth': depth_cpu.float().numpy().reshape(S, H, W),
                   'c2w': cam_poses, 'K': cam_intrs,
                   'rgb': (imgs[0].permute(0, 2, 3, 1) * 255).to(torch.uint8).numpy()}
            keep, visibility_timings = filter_points_by_visibility(
                pts_np, cols_np, raw, filter_mask, device=device,
                conflict_ratio=config.visibility_conflict_ratio)
            pts_np, cols_np = pts_np[keep], cols_np[keep]
            timings.update(visibility_timings)
        cloud = pts_np, cols_np

    def frames():
        for i in range(S):
            yield imgs[0, i].cpu(), {
                "camera_poses": cam_poses[i], "camera_intrs": cam_intrs[i],
                "depth": depth_cpu[i].float().numpy(), "depth_conf": conf_cpu[i].float().numpy(),
            }

    start = time.perf_counter()
    export_sequence(
        outdir, img_paths, frames(), {"model": "worldmirror3"}, mode="window" if config.align else "single",
        formats=config.export_format, fps=config.fps, max_points=config.max_points, point_cloud=cloud,
        image_loader=load_rgb_image, timestamps=timestamps,
    )
    timings["export"] = time.perf_counter() - start
    return {"points": len(cloud[0]) if cloud is not None else 0,
            "points_before_visibility": points_before_visibility, "timing": timings}


def _cuda_voxel_labels(points, voxel_size, device):
    """Use GPU memory for integer sorting, retaining the exact NumPy voxel boundaries."""
    voxels = torch.empty((len(points), 3), device=device, dtype=torch.int64)
    batch = 1_000_000
    for i in range(0, len(points), batch):
        xyz = np.floor(points[i:i+batch] / voxel_size).astype(np.int64)
        voxels[i:i+batch].copy_(torch.from_numpy(xyz))
    voxels.sub_(voxels.amin(dim=0))
    nx, ny, nz = (voxels.amax(dim=0) + 1).tolist()
    if nx * ny * nz > np.iinfo(np.int64).max:
        return None  # Use the original lexicographic row fallback.
    keys = voxels[:, 0].contiguous()
    keys.mul_(ny).add_(voxels[:, 1]).mul_(nz).add_(voxels[:, 2])
    del voxels
    _, labels = torch.unique(keys, sorted=True, return_inverse=True)
    # Even an unfiltered 400 x 768 x 768 cloud fits signed int32. Keep
    # the original point order and float64 bincount reductions on CPU.
    return labels.int().cpu().numpy()


def _compress_points_voxel_then_sample(pts_np, cols_np, max_points=2000000, voxel_size=0.005,
                                       *, device=None):
    """Compress a point cloud by voxel averaging, then cap the point count.

    1) Average points and colors that fall into the same voxel.
    2) Uniformly sample voxels if more than ``max_points`` remain.
    """
    n_in = int(pts_np.shape[0])
    if n_in == 0:
        return (pts_np, cols_np)
    if voxel_size > 0:
        inv = None
        if n_in >= _CUDA_VOXEL_THRESHOLD and device is not None and torch.device(device).type == 'cuda':
            try:
                inv = _cuda_voxel_labels(pts_np, voxel_size, device)
            except torch.cuda.OutOfMemoryError:
                # A chunked reconstruction may fit on a smaller card even when
                # sorting the combined cloud does not. The CPU order is identical.
                print('[Save] Insufficient GPU memory for voxel sorting; using CPU')
        if inv is None:
            voxel = np.floor(pts_np / voxel_size).astype(np.int64)
            voxel -= voxel.min(axis=0, keepdims=True)
            spans = voxel.max(axis=0) + 1
            key_capacity = int(spans[0]) * int(spans[1]) * int(spans[2])
            if key_capacity <= np.iinfo(np.int64).max:
                keys = (voxel[:, 0] * spans[1] + voxel[:, 1]) * spans[2] + voxel[:, 2]
                del voxel
                _, inv = np.unique(keys, return_inverse=True)
                del keys
            else:
                _, inv = np.unique(voxel, axis=0, return_inverse=True)
                del voxel
        k = int(inv.max()) + 1
        if k < n_in:
            voxel_count = k
            sampled = 0 < max_points < k
            if sampled:
                # Sample voxel ids before averaging so that only kept voxels are
                # accumulated; the per-voxel summation order and rounding are unchanged.
                chosen = np.random.default_rng(42).choice(k, size=max_points, replace=False)
                lookup = np.full(k, -1, dtype=inv.dtype)
                lookup[chosen] = np.arange(max_points, dtype=inv.dtype)
                labels = lookup[inv]
                del lookup, chosen, inv
                selected = labels >= 0
                inv = labels[selected]
                pts_np, cols_np = pts_np[selected], cols_np[selected]
                del labels, selected
                k = max_points
            counts = np.bincount(inv, minlength=k).astype(np.float32)
            counts = np.maximum(counts, 1.0)
            pts_sum = np.stack([np.bincount(inv, weights=pts_np[:, 0], minlength=k), np.bincount(
                inv, weights=pts_np[:, 1], minlength=k), np.bincount(inv, weights=pts_np[:, 2], minlength=k)], axis=1).astype(np.float32)
            pts_np = pts_sum / counts[:, None]
            cols_sum = np.stack([np.bincount(inv, weights=cols_np[:, 0].astype(np.float32), minlength=k), np.bincount(
                inv, weights=cols_np[:, 1].astype(np.float32), minlength=k), np.bincount(inv, weights=cols_np[:, 2].astype(np.float32), minlength=k)], axis=1)
            cols_np = np.clip(np.round(cols_sum / counts[:, None]), 0, 255).astype(np.uint8)
            print(f'[Save] Points voxel prune: {n_in} -> {voxel_count} (voxel_size={voxel_size})')
            if sampled:
                print(f'[Save] Points sample cap: {voxel_count} -> {max_points}')
    n_after_voxel = int(pts_np.shape[0])
    if max_points > 0 and n_after_voxel > max_points:
        rng = np.random.default_rng(42)
        keep_idx = rng.choice(n_after_voxel, size=max_points, replace=False)
        pts_np = pts_np[keep_idx]
        cols_np = cols_np[keep_idx]
        print(f'[Save] Points sample cap: {n_after_voxel} -> {max_points}')
    return (pts_np, cols_np)


def _compute_points_from_depth(depth_pred, imgs, extrinsics, intrinsics, S, H, W, filter_mask=None):
    """Back-project depth into a colored world-space point cloud.

    Pixels where ``filter_mask`` ([S, H, W] bool) is False are discarded.
    Returns ``(pts_np [N, 3] float32, cols_np [N, 3] uint8)``.
    """
    depth_pred = depth_pred.float()
    extrinsics = extrinsics.float()
    intrinsics = intrinsics.float()
    # Avoid retaining both per-frame arrays and another full concatenated cloud.
    capacity = int(np.count_nonzero(filter_mask)) if filter_mask is not None else S * H * W
    pts_np = np.empty((capacity, 3), dtype=np.float32)
    cols_np = np.empty((capacity, 3), dtype=np.uint8)
    offset = 0
    for i in range(S):
        d = depth_pred[0, i, :, :, 0]
        w2c = extrinsics[i][:3, :4]
        w2c = torch.cat([w2c, torch.tensor([[0, 0, 0, 1]], device=w2c.device)], dim=0)
        c2w = torch.linalg.inv(w2c)[:3, :4]
        K = intrinsics[i]
        pts_i, _, mask = depth_to_world_coords_points(d[None], c2w[None], K[None])
        img_colors = (imgs[0, i].permute(1, 2, 0) * 255).to(torch.uint8)
        valid = mask[0]
        if filter_mask is not None:
            fm = torch.from_numpy(filter_mask[i]).to(valid.device)
            valid = valid & fm
        points = pts_i[0][valid]
        end = offset + len(points)
        pts_np[offset:end] = points.detach().cpu().numpy()
        cols_np[offset:end] = img_colors[valid].detach().cpu().numpy()
        offset = end
    return pts_np[:offset], cols_np[:offset]
