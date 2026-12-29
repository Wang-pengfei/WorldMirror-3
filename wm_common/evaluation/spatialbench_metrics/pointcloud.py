"""SpatialBench metrics adapted from benchmark/evaluation/metrics.py and alignment.py."""

from __future__ import annotations

import os
import time

import numpy as np


_KDTREE_WORKERS = int(
    os.environ.get("BENCHMARK_PC_WORKERS", max(1, (os.cpu_count() or 4) // 4))
)

POINTCLOUD_ELIGIBLE_DATASETS = {
    "scannetpp",
    "nrgbd",
    "dtu",
    "7scenes",
    "hiroom",
}
POINTCLOUD_ELIGIBLE_DENSITIES = {"medium", "dense"}

POINTCLOUD_EVAL_PARAMS = {
    "scannetpp": {"down_sample": 0.02, "threshold": 0.05, "crop_margin": 0.1},
    "7scenes": {"down_sample": 4.0 / 512, "threshold": 0.05, "crop_margin": None},
    "hiroom": {"down_sample": 4.0 / 512, "threshold": 0.05, "crop_margin": None},
    "eth3d": {"down_sample": 4.0 / 512 * 5, "threshold": 0.05 * 5, "crop_margin": None},
    "nrgbd": {"down_sample": 0.02, "threshold": 0.05, "crop_margin": 0.1},
    "dtu": {"down_sample": 0.01, "threshold": 0.05, "crop_margin": 0.1},
}
_POINTCLOUD_EVAL_DEFAULT = {"down_sample": 0.02, "threshold": 0.05, "crop_margin": 0.1}

POINTCLOUD_FUSION_PARAMS = {
    "scannetpp": {
        "voxel_length": 0.02,
        "sdf_trunc": 0.15,
        "max_depth": 5.0,
        "sampling_number": 1_000_000,
    },
    "7scenes": {
        "voxel_length": 4.0 / 512,
        "sdf_trunc": 0.04,
        "max_depth": 1_000_000.0,
        "sampling_number": 1_000_000,
    },
    "hiroom": {
        "voxel_length": 4.0 / 512,
        "sdf_trunc": 0.04,
        "max_depth": 10_000.0,
        "sampling_number": 1_000_000,
    },
    "eth3d": {
        "voxel_length": 4.0 / 512 * 5,
        "sdf_trunc": 0.04 * 5,
        "max_depth": 100_000.0,
        "sampling_number": 1_000_000,
    },
}
_POINTCLOUD_FUSION_DEFAULT = POINTCLOUD_FUSION_PARAMS["scannetpp"]


def get_pointcloud_eval_params(source_dataset):
    return POINTCLOUD_EVAL_PARAMS.get(source_dataset, _POINTCLOUD_EVAL_DEFAULT)


def get_pointcloud_fusion_params(source_dataset):
    return POINTCLOUD_FUSION_PARAMS.get(source_dataset, _POINTCLOUD_FUSION_DEFAULT)


def should_run_pointcloud_eval(source_dataset, tags):
    if source_dataset not in POINTCLOUD_ELIGIBLE_DATASETS:
        return False
    density = (tags or {}).get("view_density")
    return density in POINTCLOUD_ELIGIBLE_DENSITIES


def _voxel_downsample_np(points, voxel_size):
    if voxel_size is None or voxel_size <= 0 or len(points) == 0:
        return np.ascontiguousarray(points, dtype=np.float32)

    pts = np.asarray(points, dtype=np.float32)
    keys = np.floor(pts / float(voxel_size)).astype(np.int64)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(inv, kind="stable")
    pts_sorted = pts[order]
    offsets = np.concatenate(([0], np.cumsum(counts)))
    sums = np.add.reduceat(pts_sorted, offsets[:-1], axis=0)
    return (sums / counts[:, None]).astype(np.float32)


def compute_pointcloud_metrics(
    pred_pc, gt_pc, threshold=0.05, down_sample=0.02, crop_margin=None
):
    empty_result = {
        "f_score": 0.0,
        "overall": float("inf"),
        "acc": float("inf"),
        "comp": float("inf"),
        "precision": 0.0,
        "recall": 0.0,
    }
    if len(pred_pc) == 0 or len(gt_pc) == 0:
        return empty_result

    try:
        from scipy.spatial import cKDTree
    except ImportError:
        return {k: float("nan") for k in empty_result}

    pred_pc = np.ascontiguousarray(pred_pc, dtype=np.float32)
    gt_pc = np.ascontiguousarray(gt_pc, dtype=np.float32)

    t0 = time.time()
    n_pred_raw, n_gt_raw = len(pred_pc), len(gt_pc)

    if crop_margin is not None and crop_margin >= 0:
        lo = gt_pc.min(axis=0) - float(crop_margin)
        hi = gt_pc.max(axis=0) + float(crop_margin)
        mask = np.all((pred_pc >= lo) & (pred_pc <= hi), axis=1)
        pred_pc = pred_pc[mask]

    if down_sample is not None and down_sample > 0:
        pred_pc = _voxel_downsample_np(pred_pc, down_sample)
        gt_pc = _voxel_downsample_np(gt_pc, down_sample)

    print(
        f"[metric:pointcloud] pred n={n_pred_raw}->{len(pred_pc)} | "
        f"gt n={n_gt_raw}->{len(gt_pc)} | "
        f"down_sample={down_sample} crop_margin={crop_margin} threshold={threshold}"
    )

    if len(pred_pc) == 0 or len(gt_pc) == 0:
        return empty_result

    tree_pred = cKDTree(pred_pc)
    tree_gt = cKDTree(gt_pc)
    dist_pred_to_gt, _ = tree_gt.query(pred_pc, workers=_KDTREE_WORKERS)
    dist_gt_to_pred, _ = tree_pred.query(gt_pc, workers=_KDTREE_WORKERS)

    accuracy = float(np.mean(dist_pred_to_gt))
    completeness = float(np.mean(dist_gt_to_pred))
    overall = (accuracy + completeness) / 2

    precision = float(np.mean(dist_pred_to_gt < threshold))
    recall = float(np.mean(dist_gt_to_pred < threshold))
    if precision + recall < 1e-8:
        f_score = 0.0
    else:
        f_score = 2 * precision * recall / (precision + recall)

    print(
        f"[metric:pointcloud] elapsed={time.time()-t0:.2f}s "
        f"f_score={f_score:.4f} overall={overall:.4f}"
    )

    return {
        "f_score": float(f_score),
        "overall": float(overall),
        "acc": float(accuracy),
        "comp": float(completeness),
        "precision": float(precision),
        "recall": float(recall),
    }


def fuse_depth_to_pointcloud(
    depths,
    extrinsics,
    intrinsics,
    images_raw,
    voxel_length=None,
    sdf_trunc=None,
    max_depth=None,
    num_points=None,
    source_dataset=None,
    save_mesh_path=None,
    save_pcd_path=None,
):
    """TSDF-fuse per-frame depth maps into a world-coordinate point cloud.

    Verbatim from SpatialBench/.../metrics.py -- requires open3d 0.18+.
    """
    import open3d as o3d

    fp = get_pointcloud_fusion_params(source_dataset)
    voxel_length = float(
        voxel_length if voxel_length is not None else fp["voxel_length"]
    )
    sdf_trunc = float(sdf_trunc if sdf_trunc is not None else fp["sdf_trunc"])
    max_depth = float(max_depth if max_depth is not None else fp["max_depth"])
    num_points = int(num_points if num_points is not None else fp["sampling_number"])

    depths = np.asarray(depths, dtype=np.float32)
    if depths.ndim != 3:
        return np.zeros((0, 3), dtype=np.float32)
    N, Hd, Wd = depths.shape

    ext = np.asarray(extrinsics, dtype=np.float64)
    if ext.shape == (N, 3, 4):
        ext4 = np.broadcast_to(np.eye(4, dtype=np.float64), (N, 4, 4)).copy()
        ext4[:, :3, :] = ext
        ext = ext4
    if ext.shape != (N, 4, 4):
        raise ValueError(f"extrinsics shape {ext.shape} not in {{(N,3,4), (N,4,4)}}")
    w2c = np.linalg.inv(ext)

    K = np.asarray(intrinsics, dtype=np.float64)
    if K.shape == (3, 3):
        K = np.broadcast_to(K, (N, 3, 3)).copy()
    if K.shape != (N, 3, 3):
        raise ValueError(f"intrinsics shape {K.shape} not in {{(3,3), (N,3,3)}}")

    imgs = _prepare_tsdf_colors(images_raw, N=N, Hd=Hd, Wd=Wd)

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_length,
        sdf_trunc=sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )
    integrated = 0
    for i in range(N):
        depth_i = depths[i]
        finite = np.isfinite(depth_i) & (depth_i > 1e-6)
        if not finite.any():
            continue
        depth_clean = np.where(finite, depth_i, 0.0).astype(np.float32)

        color_o3d = o3d.geometry.Image(np.ascontiguousarray(imgs[i]))
        depth_o3d = o3d.geometry.Image(np.ascontiguousarray(depth_clean))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_o3d,
            depth_o3d,
            depth_trunc=max_depth,
            convert_rgb_to_intensity=False,
            depth_scale=1.0,
        )
        Ki = K[i]
        ixt_o3d = o3d.camera.PinholeCameraIntrinsic(
            Wd,
            Hd,
            float(Ki[0, 0]),
            float(Ki[1, 1]),
            float(Ki[0, 2]),
            float(Ki[1, 2]),
        )
        volume.integrate(rgbd, ixt_o3d, w2c[i])
        integrated += 1

    if integrated == 0:
        return np.zeros((0, 3), dtype=np.float32)

    mesh = volume.extract_triangle_mesh()
    if len(mesh.triangles) == 0:
        return np.zeros((0, 3), dtype=np.float32)

    if save_mesh_path:
        os.makedirs(os.path.dirname(save_mesh_path) or ".", exist_ok=True)
        mesh.compute_vertex_normals()
        o3d.io.write_triangle_mesh(save_mesh_path, mesh)

    try:
        random_seed = os.environ.get("SB_PC_RANDOM_SEED", "").strip()
        if random_seed:
            o3d.utility.random.seed(int(random_seed))
        pcd = mesh.sample_points_uniformly(number_of_points=num_points)
    except Exception:
        rng = np.random.default_rng(seed=42)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(
            rng.uniform(-1.0, 1.0, size=(num_points, 3))
        )

    if save_pcd_path:
        os.makedirs(os.path.dirname(save_pcd_path) or ".", exist_ok=True)
        o3d.io.write_point_cloud(save_pcd_path, pcd)

    pts = np.asarray(pcd.points, dtype=np.float32)
    return np.ascontiguousarray(pts)


def _prepare_tsdf_colors(images_raw, N, Hd, Wd):
    if images_raw is None:
        return np.full((N, Hd, Wd, 3), 128, dtype=np.uint8)

    imgs = images_raw
    try:
        import torch

        if isinstance(imgs, torch.Tensor):
            imgs = imgs.detach().cpu().numpy()
    except ImportError:
        pass
    imgs = np.asarray(imgs)

    if imgs.ndim == 4 and imgs.shape[1] == 3 and imgs.shape[-1] != 3:
        imgs = np.transpose(imgs, (0, 2, 3, 1))
    if imgs.ndim != 4 or imgs.shape[-1] != 3 or imgs.shape[0] != N:
        return np.full((N, Hd, Wd, 3), 128, dtype=np.uint8)

    if imgs.dtype != np.uint8:
        scale = 255.0 if float(np.nanmax(imgs)) <= 1.5 else 1.0
        imgs = np.clip(imgs * scale, 0.0, 255.0).astype(np.uint8)

    Hi, Wi = imgs.shape[1], imgs.shape[2]
    if (Hi, Wi) != (Hd, Wd):
        try:
            import cv2

            imgs = np.stack(
                [cv2.resize(im, (Wd, Hd), interpolation=cv2.INTER_AREA) for im in imgs],
                axis=0,
            )
        except Exception:
            return np.full((N, Hd, Wd, 3), 128, dtype=np.uint8)

    return np.ascontiguousarray(imgs, dtype=np.uint8)


def unproject_to_pointcloud(depths, extrinsics, intrinsics, valid_masks):
    all_points = []
    N, H, W = depths.shape

    for i in range(N):
        mask = valid_masks[i]
        if not mask.any():
            continue

        depth = depths[i]
        K = intrinsics[i]
        pose = extrinsics[i]

        v, u = np.where(mask)
        z = depth[v, u]

        x = (u - K[0, 2]) * z / K[0, 0]
        y = (v - K[1, 2]) * z / K[1, 1]
        pts_cam = np.stack([x, y, z], axis=1)

        R = pose[:3, :3]
        t = pose[:3, 3]
        pts_world = (R @ pts_cam.T).T + t

        all_points.append(pts_world)

    if not all_points:
        return np.zeros((0, 3), dtype=np.float32)

    return np.concatenate(all_points, axis=0).astype(np.float32)
