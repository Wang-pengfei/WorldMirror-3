"""SpatialBench multi-view protocol: metric depth, C2W poses and scene-weighted summaries."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.spatial.transform import Rotation


def depth_metrics(pred, gt, valid):
    """One median ratio over all valid pixels of the scene, not one per image."""
    if not valid.any():
        raise ValueError("Depth evaluation requires valid GT pixels")
    # Boolean indexing makes copies. Partition them in place, one at a time, as
    # a dense sequence can contain hundreds of millions of depth samples.
    scale = float(np.median(gt[valid], overwrite_input=True)
                  / (np.median(pred[valid], overwrite_input=True) + 1e-8))
    sums = defaultdict(float)
    count = 0
    temporal = []
    previous = None
    for i, mask in enumerate(valid):
        aligned = pred[i] * scale
        keep = mask & (aligned > 1e-6) & (gt[i] > 1e-6)
        p, g = aligned[keep], gt[i][keep]
        count += p.size
        err = np.abs(p - g)
        ratio = np.maximum(p / g, g / p)
        sums["abs_rel"] += (err / g).sum(dtype=np.float64)
        sums["sq_rel"] += (err**2 / g).sum(dtype=np.float64)
        sums["rmse"] += (err**2).sum(dtype=np.float64)
        sums["log_rmse"] += ((np.log(p) - np.log(g))**2).sum(dtype=np.float64)
        for power in (1, 2, 3):
            key = "delta_1.25" if power == 1 else f"delta_1.25^{power}"
            sums[key] += np.count_nonzero(ratio < 1.25**power)
        for percent in (3, 5, 10):
            sums[f"inlier_1_{percent:02d}"] += np.count_nonzero(ratio < 1 + percent / 100)
        if previous is not None:
            both = mask & valid[i - 1]
            if both.any():
                dp = np.abs(aligned[both] - previous[both]).mean()
                dg = np.abs(gt[i][both] - gt[i - 1][both]).mean()
                temporal.append(abs(float(dp) - float(dg)))
        previous = aligned
    if not count:
        raise ValueError("No positive aligned predictions on valid GT pixels")
    result = {key: float(total / count) for key, total in sums.items()}
    for name in ("rmse", "log_rmse"):
        result[name] **= 0.5
    return result, float(np.mean(temporal)) if temporal else None


def homogeneous(poses):
    matrices = np.broadcast_to(np.eye(4), (len(poses), 4, 4)).copy()
    matrices[:, :3] = poses[:, :3, :4]
    return matrices


def inverse(poses):
    out = np.zeros_like(poses)
    rotation = poses[:, :3, :3].transpose(0, 2, 1)
    out[:, :3, :3] = rotation
    out[:, :3, 3:] = -rotation @ poses[:, :3, 3:]
    if out.shape[1] == 4:
        out[:, 3, 3] = 1
    return out


def normalized_gt(poses, depth, intrinsic, valid):
    """Anchor GT at view zero, scaling translations by the mean world-point norm."""
    c2w = homogeneous(poses)
    c2w = inverse(c2w[:1]) @ c2w
    total, count = 0.0, 0
    for camera, z, k, keep in zip(c2w, depth, intrinsic, valid):
        v, u = np.nonzero(keep)
        if not u.size:
            continue
        d = z[keep].astype(np.float64)
        points = np.column_stack(((u - k[0, 2]) * d / k[0, 0], (v - k[1, 2]) * d / k[1, 1], d))
        points = points @ camera[:3, :3].T + camera[:3, 3]
        total += np.linalg.norm(points, axis=1).sum()
        count += len(points)
    if count and total / count > 1e-8:
        c2w[:, :3, 3] /= total / count
    return inverse(c2w)[:, :3].astype(np.float32)


def pose_metrics(pred_w2c, gt_w2c):
    """Pairwise inv(W_i) @ W_j. Accumulate one-degree histograms in bounded batches."""
    n = len(gt_w2c)
    if n < 2:
        raise ValueError("Pairwise pose metrics need at least two views")
    pred, gt = homogeneous(pred_w2c), homogeneous(gt_w2c)
    i, j = np.triu_indices(n, 1)
    bins = {t: np.zeros(t, np.int64) for t in (3, 5, 15, 30)}
    counts = defaultdict(int)
    for start in range(0, len(i), 65536):
        first, second = i[start:start + 65536], j[start:start + 65536]
        p, g = (inverse(w[first]) @ w[second] for w in (pred, gt))
        qp, qg = (Rotation.from_matrix(r[:, :3, :3]).as_quat() for r in (p, g))
        dot = np.sum(qp * qg, axis=1)
        rot = np.degrees(np.arccos(np.clip(2 * dot**2 - 1, -1, 1)))
        a, b = (r[:, :3, 3] for r in (p, g))
        a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-15)
        b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-15)
        # SpatialBench treats opposite translation directions as equivalent.
        trans = np.degrees(np.arccos(np.clip(np.abs(np.sum(a * b, axis=1)), 0, 1)))
        worst = np.maximum(rot, trans).astype(np.float32)
        for threshold in (3, 5):
            counts[f"racc_{threshold}"] += np.count_nonzero(rot < threshold)
            counts[f"tacc_{threshold}"] += np.count_nonzero(trans < threshold)
        for threshold, hist in bins.items():
            hist += np.histogram(worst, bins=np.arange(threshold + 1))[0]
    metrics = {key: value / len(i) for key, value in counts.items()}
    for threshold, hist in bins.items():
        metrics[f"auc_{threshold}"] = float(np.cumsum(hist / len(i)).mean())
    return metrics


def align_cameras(pred, gt, *, mesh=False):
    """Fit proper Sim(3) on camera centers. TSDF and trajectory use different scales."""
    dtype = np.float32 if mesh else np.float64
    a, b = (p[:, :3, 3].astype(dtype) for p in (pred, gt))
    x, y = a - a.mean(0), b - b.mean(0)
    covariance = x.T @ y
    u, singular, vt = np.linalg.svd(covariance if mesh else covariance / len(x))
    signs = np.array([1, 1, np.sign(np.linalg.det(vt.T @ u.T))])
    rotation = (vt.T * signs) @ u.T
    if mesh:
        norm = np.linalg.norm(x)
        scale = float(np.linalg.norm(y) / norm) if norm >= 1e-8 else 1.0
    else:
        scale = float((singular @ signs) / max(np.sum(x**2) / len(x), 1e-10))
    translation = b.mean(0) - scale * rotation @ a.mean(0)
    rotation, translation = rotation.astype(dtype), translation.astype(dtype)
    aligned = np.empty((len(a), 3, 4), dtype=dtype)
    aligned[:, :, :3] = np.einsum("ij,njk->nik", rotation, pred[:, :3, :3])
    aligned[:, :, 3] = scale * (a @ rotation.T) + translation
    return aligned, scale


def trajectory_metrics(pred, gt):
    aligned, _ = align_cameras(pred, gt)
    residual = aligned[:, :, 3] - gt[:, :3, 3]
    ate = np.sqrt(np.mean(np.sum(residual**2, axis=1)))
    p, g = homogeneous(aligned), homogeneous(gt)
    p_rel, g_rel = (np.linalg.inv(x[:-1]) @ x[1:] for x in (p, g))
    diff = np.linalg.inv(g_rel) @ p_rel
    return {
        "ate": float(ate),
        "rpe_t": float(np.linalg.norm(diff[:, :3, 3], axis=1).mean()),
        "rpe_r": float(np.degrees(Rotation.from_matrix(diff[:, :3, :3]).magnitude()).mean()),
    }


def evaluate(scene, data, predictions, mesh=None):
    gt, depth, k = data["extrinsic"], data["depth"], data["intrinsic"]
    pred, predicted_depth = predictions["extrinsic"], predictions["depth"]
    for key in ("extrinsic", "intrinsic", "depth"):
        if predictions[key].shape != data[key].shape or not np.isfinite(predictions[key]).all():
            raise ValueError(f"{scene.key}: missing views, invalid shape or nonfinite {key}")
    valid = np.isfinite(depth) & (depth > 0)
    result = dict(scene_id=scene.scene_id, source_dataset=scene.source, tags=data["tags"], num_frames=len(gt))
    if scene.source != "kitti_odometry":
        result["depth"], tgm = depth_metrics(predicted_depth, depth, valid)
        if tgm is not None:
            result["tgm"] = {"tgm": tgm}
    result["camera"] = pose_metrics(inverse(pred), normalized_gt(gt, depth, k, valid))
    if scene.density != "sparse":
        result["trajectory"] = trajectory_metrics(pred, gt)
    if mesh is not None:
        from .pointcloud import evaluate_surface
        aligned, scale = align_cameras(pred, gt, mesh=True)
        result["pointcloud_pred_pose"] = evaluate_surface(
            scene.source, mesh, data["images"], predicted_depth * scale, aligned, predictions["intrinsic"]
        )
    return result


def aggregate(rows):
    """Report sample counts per metric: KITTI has no depth and only some scenes have meshes."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["source_dataset"]].append(row)

    def values(records):
        result = defaultdict(list)
        for record in records:
            for group in ("depth", "camera", "trajectory", "pointcloud_pred_pose", "tgm"):
                for name, value in record.get(group, {}).items():
                    if not np.isfinite(value):
                        raise ValueError(f"{record['scene_id']}: nonfinite {group}/{name}")
                    result[f"{group}/{name}"].append(value)
        return result

    def means(series):
        return {key: float(np.mean(items)) for key, items in series.items()}

    all_values = values(rows)
    datasets = {source: means(values(records)) for source, records in sorted(groups.items())}
    return {
        "scenes": len(rows),
        "frames": sum(row["num_frames"] for row in rows),
        "metric_counts": {k: len(v) for k, v in all_values.items()},
        "scene_weighted": means(all_values),
        "macro_dataset": means({k: [m[k] for m in datasets.values() if k in m] for k in all_values}),
        "per_dataset": datasets,
    }
