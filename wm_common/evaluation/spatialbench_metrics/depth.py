"""SpatialBench metrics adapted from benchmark/evaluation/metrics.py and alignment.py."""

from __future__ import annotations

import numpy as np


def median_scale_alignment(pred_depth, gt_depth, valid_mask):
    """Median scaling alignment: scale = median(gt) / median(pred)."""
    pred_valid = pred_depth[valid_mask]
    gt_valid = gt_depth[valid_mask]
    if len(pred_valid) == 0 or np.median(pred_valid) < 1e-8:
        return pred_depth.copy(), 1.0
    scale = float(np.median(gt_valid) / np.median(pred_valid))
    aligned_pred = pred_depth * scale
    return aligned_pred, scale


def lstsq_alignment(pred_depth, gt_depth, valid_mask):
    """Least-squares affine alignment: gt ≈ s * pred + t."""
    pred_valid = pred_depth[valid_mask].flatten()
    gt_valid = gt_depth[valid_mask].flatten()
    if len(pred_valid) < 2:
        return pred_depth.copy(), 1.0, 0.0
    A = np.stack([pred_valid, np.ones_like(pred_valid)], axis=1)
    result = np.linalg.lstsq(A, gt_valid, rcond=None)
    s, t = result[0]
    aligned_pred = pred_depth * s + t
    return aligned_pred, float(s), float(t)


def compute_depth_metrics(pred, gt, valid_mask):
    pred = np.asanyarray(pred)
    gt = np.asanyarray(gt)
    vm = np.asarray(valid_mask, dtype=bool)
    print(
        f"[metric:depth] pred shape={pred.shape} dtype={pred.dtype} | "
        f"gt shape={gt.shape} dtype={gt.dtype} | "
        f"valid_mask shape={vm.shape} valid={int(vm.sum())}/{vm.size}"
    )
    if pred.shape == vm.shape and gt.shape == vm.shape and vm.any():
        pv, gv = pred[vm], gt[vm]
        print(
            f"[metric:depth] masked pixels n={pv.size} | "
            f"pred min/max/mean={np.nanmin(pv):.6g}/{np.nanmax(pv):.6g}/{np.nanmean(pv):.6g} | "
            f"gt min/max/mean={np.nanmin(gv):.6g}/{np.nanmax(gv):.6g}/{np.nanmean(gv):.6g}"
        )

    pred_valid = pred[valid_mask]
    gt_valid = gt[valid_mask]

    nan_keys = [
        "abs_rel",
        "sq_rel",
        "rmse",
        "log_rmse",
        "delta_1.25",
        "delta_1.25^2",
        "delta_1.25^3",
        "inlier_1_03",
        "inlier_1_05",
        "inlier_1_10",
    ]
    if len(pred_valid) == 0:
        return {k: float("nan") for k in nan_keys}

    mask = (pred_valid > 1e-6) & (gt_valid > 1e-6)
    pred_valid = pred_valid[mask]
    gt_valid = gt_valid[mask]

    if len(pred_valid) == 0:
        return {k: float("nan") for k in nan_keys}

    abs_rel = float(np.mean(np.abs(pred_valid - gt_valid) / gt_valid))
    sq_rel = float(np.mean(((pred_valid - gt_valid) ** 2) / gt_valid))
    rmse = float(np.sqrt(np.mean((pred_valid - gt_valid) ** 2)))
    log_rmse = float(np.sqrt(np.mean((np.log(pred_valid) - np.log(gt_valid)) ** 2)))

    ratio = np.maximum(pred_valid / gt_valid, gt_valid / pred_valid)
    delta_1 = float(np.mean(ratio < 1.25))
    delta_2 = float(np.mean(ratio < 1.25**2))
    delta_3 = float(np.mean(ratio < 1.25**3))
    inlier_1_03 = float(np.mean(ratio < 1.03))
    inlier_1_05 = float(np.mean(ratio < 1.05))
    inlier_1_10 = float(np.mean(ratio < 1.10))

    return {
        "abs_rel": abs_rel,
        "sq_rel": sq_rel,
        "rmse": rmse,
        "log_rmse": log_rmse,
        "delta_1.25": delta_1,
        "delta_1.25^2": delta_2,
        "delta_1.25^3": delta_3,
        "inlier_1_03": inlier_1_03,
        "inlier_1_05": inlier_1_05,
        "inlier_1_10": inlier_1_10,
    }


# ---------------------------------------------------------------------------
# TGM
# ---------------------------------------------------------------------------


def compute_tgm_metric(pred_depth, gt_depth, valid_mask):
    pred = np.asarray(pred_depth)
    gt = np.asarray(gt_depth)
    vm = np.asarray(valid_mask, dtype=bool)
    N = len(pred)
    print(
        f"[metric:tgm] pred shape={pred.shape} dtype={pred.dtype} | "
        f"gt shape={gt.shape} dtype={gt.dtype} | "
        f"valid_mask shape={vm.shape} | N={N}"
    )
    if N < 2:
        return {"tgm": float("nan")}
    diffs = []
    for i in range(N - 1):
        m = vm[i] & vm[i + 1]
        if not m.any():
            continue
        pred_delta = float(np.mean(np.abs(pred[i + 1][m] - pred[i][m])))
        gt_delta = float(np.mean(np.abs(gt[i + 1][m] - gt[i][m])))
        diffs.append(abs(pred_delta - gt_delta))
    if not diffs:
        return {"tgm": float("nan")}
    return {"tgm": float(np.mean(diffs))}
