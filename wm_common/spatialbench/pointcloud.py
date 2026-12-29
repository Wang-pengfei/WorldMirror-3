"""SpatialBench predicted-camera TSDF and 5 cm surface metrics. Open3D is optional."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .metrics import homogeneous


# (TSDF voxel size, SDF truncation, depth truncation, evaluation voxel size, bbox margin)
PARAMS = {
    "scannetpp": (0.02, 0.15, 5.0, 0.02, 0.1),
    "nrgbd": (0.02, 0.15, 5.0, 0.02, 0.1),
    "dtu": (0.02, 0.15, 5.0, 0.01, 0.1),
    "7scenes": (4 / 512, 0.04, 1e6, 4 / 512, None),
    "hiroom": (4 / 512, 0.04, 1e4, 4 / 512, None),
}
SAMPLES = 1_000_000


def _voxel_means(points, size):
    points = np.asarray(points, dtype=np.float32)
    keys = np.floor(points / size).astype(np.int64)
    _, labels, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(labels.reshape(-1), kind="stable")
    offsets = np.cumsum(counts) - counts
    return (np.add.reduceat(points[order], offsets) / counts[:, None]).astype(np.float32)


def surface_metrics(source, pred, gt):
    _, _, _, size, margin = PARAMS[source]
    if not len(gt) or not len(pred):
        raise ValueError("Empty reference or TSDF surface")
    if margin is not None:
        lo, hi = gt.min(0) - margin, gt.max(0) + margin
        pred = pred[((pred >= lo) & (pred <= hi)).all(1)]
    if not len(pred):
        # An entirely misplaced surface must count as zero, not a missing scene.
        return {"f_score": 0.0, "precision": 0.0, "recall": 0.0}
    pred, gt = _voxel_means(pred, size), _voxel_means(gt, size)
    p2g = cKDTree(gt).query(pred)[0]
    g2p = cKDTree(pred).query(gt)[0]
    precision, recall = float((p2g < 0.05).mean()), float((g2p < 0.05).mean())
    acc, comp = float(p2g.mean()), float(g2p.mean())
    return dict(f_score=2 * precision * recall / max(precision + recall, 1e-8),
                precision=precision, recall=recall, acc=acc, comp=comp, overall=(acc + comp) / 2)


def evaluate_surface(source, path, images, depths, c2w, intrinsics):
    import open3d as o3d

    o3d.utility.random.seed(0)
    reference = o3d.io.read_triangle_mesh(str(path))
    if len(reference.triangles):
        gt = np.asarray(reference.sample_points_uniformly(SAMPLES).points, dtype=np.float32)
    else:
        gt = np.asarray(reference.vertices, dtype=np.float32)
        if not len(gt):
            gt = np.asarray(o3d.io.read_point_cloud(str(path)).points, dtype=np.float32)
        if len(gt) > SAMPLES:
            gt = gt[np.random.RandomState(0).choice(len(gt), SAMPLES, replace=False)]
    if not len(gt):
        raise ValueError(f"No GT surface in {path}")

    voxel, trunc, far, _, _ = PARAMS[source]
    integration = o3d.pipelines.integration
    volume = integration.ScalableTSDFVolume(voxel_length=voxel, sdf_trunc=trunc,
                                             color_type=integration.TSDFVolumeColorType.RGB8)
    height, width = depths.shape[1:]
    for rgb, depth, k, w2c in zip(images, depths, intrinsics, np.linalg.inv(homogeneous(c2w))):
        keep = np.isfinite(depth) & (depth > 1e-6)
        if not keep.any():
            continue
        depth = np.where(keep, depth, 0).astype(np.float32)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(rgb)),
            o3d.geometry.Image(np.ascontiguousarray(depth)),
            depth_scale=1.0, depth_trunc=far, convert_rgb_to_intensity=False,
        )
        camera = o3d.camera.PinholeCameraIntrinsic(width, height, k[0, 0], k[1, 1], k[0, 2], k[1, 2])
        volume.integrate(rgbd, camera, w2c)
    mesh = volume.extract_triangle_mesh()
    if not len(mesh.triangles):
        raise ValueError("TSDF produced no triangles; check the depths and predicted camera scale")
    pred = np.asarray(mesh.sample_points_uniformly(SAMPLES).points, dtype=np.float32)
    return surface_metrics(source, pred, gt)
