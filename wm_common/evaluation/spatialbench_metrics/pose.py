"""SpatialBench metrics adapted from benchmark/evaluation/metrics.py and alignment.py."""

from __future__ import annotations

from itertools import combinations

import numpy as np


def procrustes_alignment(pred_poses, gt_poses):
    """Procrustes similarity-transform alignment (based on camera centers).

    Returns aligned pred poses and a dict ``{'s', 'R', 't'}``.
    """
    pred_centers = pred_poses[:, :3, 3].copy()
    gt_centers = gt_poses[:, :3, 3].copy()

    pred_mean = pred_centers.mean(axis=0)
    gt_mean = gt_centers.mean(axis=0)
    pred_centered = pred_centers - pred_mean
    gt_centered = gt_centers - gt_mean

    H = pred_centered.T @ gt_centered
    U, S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    sign_matrix = np.diag([1, 1, np.sign(d)])
    R = Vt.T @ sign_matrix @ U.T

    pred_scale = np.sqrt((pred_centered**2).sum())
    gt_scale = np.sqrt((gt_centered**2).sum())
    if pred_scale < 1e-8:
        s = 1.0
    else:
        s = gt_scale / pred_scale

    t = gt_mean - s * R @ pred_mean

    N = len(pred_poses)
    aligned_poses = np.zeros_like(pred_poses)
    for i in range(N):
        aligned_poses[i, :3, :3] = R @ pred_poses[i, :3, :3]
        aligned_poses[i, :3, 3] = s * R @ pred_poses[i, :3, 3] + t

    sim3 = {"s": float(s), "R": R, "t": t}
    return aligned_poses, sim3


def _c2w_to_w2c(c2w):
    N = c2w.shape[0]
    w2c = np.zeros_like(c2w)
    for i in range(N):
        R, t = c2w[i, :3, :3], c2w[i, :3, 3]
        w2c[i, :3, :3] = R.T
        w2c[i, :3, 3] = -R.T @ t
    return w2c


def _invert_se3_batch(se3_44):
    out = se3_44.copy()
    R = se3_44[:, :3, :3]
    t = se3_44[:, :3, 3:]
    R_inv = R.transpose(0, 2, 1)
    t_inv = -np.matmul(R_inv, t)
    out[:, :3, :3] = R_inv
    out[:, :3, 3:] = t_inv
    return out


def _mat_to_quat(R):
    N = R.shape[0]
    q = np.zeros((N, 4), dtype=np.float64)
    m00, m11, m22 = R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]
    trace = m00 + m11 + m22

    c0 = trace > 0
    if c0.any():
        s = np.sqrt(np.maximum(trace[c0] + 1.0, 1e-10)) * 2
        q[c0, 0] = 0.25 * s
        q[c0, 1] = (R[c0, 2, 1] - R[c0, 1, 2]) / s
        q[c0, 2] = (R[c0, 0, 2] - R[c0, 2, 0]) / s
        q[c0, 3] = (R[c0, 1, 0] - R[c0, 0, 1]) / s

    c1 = ~c0 & (m00 > m11) & (m00 > m22)
    if c1.any():
        s = np.sqrt(np.maximum(1.0 + m00[c1] - m11[c1] - m22[c1], 1e-10)) * 2
        q[c1, 0] = (R[c1, 2, 1] - R[c1, 1, 2]) / s
        q[c1, 1] = 0.25 * s
        q[c1, 2] = (R[c1, 0, 1] + R[c1, 1, 0]) / s
        q[c1, 3] = (R[c1, 0, 2] + R[c1, 2, 0]) / s

    c2 = ~c0 & ~c1 & (m11 > m22)
    if c2.any():
        s = np.sqrt(np.maximum(1.0 + m11[c2] - m00[c2] - m22[c2], 1e-10)) * 2
        q[c2, 0] = (R[c2, 0, 2] - R[c2, 2, 0]) / s
        q[c2, 1] = (R[c2, 0, 1] + R[c2, 1, 0]) / s
        q[c2, 2] = 0.25 * s
        q[c2, 3] = (R[c2, 1, 2] + R[c2, 2, 1]) / s

    c3 = ~c0 & ~c1 & ~c2
    if c3.any():
        s = np.sqrt(np.maximum(1.0 + m22[c3] - m00[c3] - m11[c3], 1e-10)) * 2
        q[c3, 0] = (R[c3, 1, 0] - R[c3, 0, 1]) / s
        q[c3, 1] = (R[c3, 0, 2] + R[c3, 2, 0]) / s
        q[c3, 2] = (R[c3, 1, 2] + R[c3, 2, 1]) / s
        q[c3, 3] = 0.25 * s

    norms = np.linalg.norm(q, axis=1, keepdims=True)
    q = q / np.maximum(norms, 1e-10)
    return q


def _rotation_angle_quat(R_gt, R_pred, eps=1e-15):
    q_pred = _mat_to_quat(R_pred)
    q_gt = _mat_to_quat(R_gt)
    dot2 = np.sum(q_pred * q_gt, axis=1) ** 2
    loss_q = np.clip(1.0 - dot2, eps, None)
    err_q = np.arccos(np.clip(1.0 - 2.0 * loss_q, -1.0, 1.0))
    return np.degrees(err_q)


def _translation_angle(t_gt, t_pred, eps=1e-15):
    t_pred_n = t_pred / (np.linalg.norm(t_pred, axis=1, keepdims=True) + eps)
    t_gt_n = t_gt / (np.linalg.norm(t_gt, axis=1, keepdims=True) + eps)
    dot2 = np.sum(t_pred_n * t_gt_n, axis=1) ** 2
    loss_t = np.clip(1.0 - dot2, eps, None)
    err_t = np.degrees(np.arccos(np.clip(np.sqrt(1.0 - loss_t), -1.0, 1.0)))
    err_t[~np.isfinite(err_t)] = 1e6
    err_t = np.minimum(err_t, np.abs(180.0 - err_t))
    return err_t


def _calculate_auc_np(r_error, t_error, max_threshold=30):
    error_matrix = np.stack([r_error, t_error], axis=1)
    max_errors = np.max(error_matrix, axis=1)
    bins = np.arange(max_threshold + 1)
    histogram, _ = np.histogram(max_errors, bins=bins)
    num_pairs = float(len(max_errors))
    normalized_histogram = histogram.astype(float) / num_pairs
    return float(np.mean(np.cumsum(normalized_histogram)))


def cameras_evaluation(gt_w2c, pred_w2c, num_frames):
    def to_44(m34):
        N = m34.shape[0]
        m44 = np.zeros((N, 4, 4), dtype=np.float64)
        m44[:, :3, :] = m34
        m44[:, 3, 3] = 1.0
        return m44

    pred_se3 = to_44(pred_w2c.astype(np.float64))
    gt_se3 = to_44(gt_w2c.astype(np.float64))

    pairs = np.array(list(combinations(range(num_frames), 2)))
    i1, i2 = pairs[:, 0], pairs[:, 1]

    rel_gt = np.matmul(_invert_se3_batch(gt_se3[i1]), gt_se3[i2])
    rel_pred = np.matmul(_invert_se3_batch(pred_se3[i1]), pred_se3[i2])

    rel_rangle_deg = _rotation_angle_quat(rel_gt[:, :3, :3], rel_pred[:, :3, :3])
    rel_tangle_deg = _translation_angle(rel_gt[:, :3, 3], rel_pred[:, :3, 3])

    Racc_5 = float(np.mean(rel_rangle_deg < 5))
    Tacc_5 = float(np.mean(rel_tangle_deg < 5))
    Racc_3 = float(np.mean(rel_rangle_deg < 3))
    Tacc_3 = float(np.mean(rel_tangle_deg < 3))

    return (
        Racc_5,
        Tacc_5,
        Racc_3,
        Tacc_3,
        rel_rangle_deg.astype(np.float32),
        rel_tangle_deg.astype(np.float32),
    )


def compute_pose_metrics(pred_w2c, gt_w2c):
    """DA3 pairwise pose evaluation (w2c input, aligned with SpatialBench)."""
    pw = np.asarray(pred_w2c)
    gw = np.asarray(gt_w2c)
    N = len(pred_w2c)
    print(
        f"[metric:pose] pred_w2c shape={pw.shape} dtype={pw.dtype} | "
        f"gt_w2c shape={gw.shape} dtype={gw.dtype} | N={N}"
    )

    nan_result = {
        k: float("nan")
        for k in [
            "racc_3",
            "racc_5",
            "tacc_3",
            "tacc_5",
            "auc_3",
            "auc_5",
            "auc_15",
            "auc_30",
        ]
    }
    if N < 2:
        return nan_result

    try:
        Racc_5, Tacc_5, Racc_3, Tacc_3, rError, tError = cameras_evaluation(
            gt_w2c, pred_w2c, num_frames=N
        )
    except Exception:
        return nan_result

    return {
        "racc_3": float(Racc_3),
        "racc_5": float(Racc_5),
        "tacc_3": float(Tacc_3),
        "tacc_5": float(Tacc_5),
        "auc_3": _calculate_auc_np(rError, tError, max_threshold=3),
        "auc_5": _calculate_auc_np(rError, tError, max_threshold=5),
        "auc_15": _calculate_auc_np(rError, tError, max_threshold=15),
        "auc_30": _calculate_auc_np(rError, tError, max_threshold=30),
    }


# ---------------------------------------------------------------------------
# Trajectory metrics (evo Sim(3))
# ---------------------------------------------------------------------------


def _c2w_to_se3_list(c2w):
    poses = []
    for i in range(len(c2w)):
        m = np.eye(4, dtype=np.float64)
        m[:3, :] = c2w[i]
        poses.append(m)
    return poses


# Numerical degeneracy guard in GT units; physical near-static motion is audited
# separately because dataset families need not share the same length unit.
MIN_GT_RMS_RADIUS = 1e-10


def normalize_ate_by_gt_rms_radius(ate, gt_c2w):
    """Return GT RMS radius and ATE/radius in percent (not path drift)."""
    positions = np.asarray(gt_c2w, dtype=np.float64)[:, :3, 3]
    if len(positions) < 2 or not np.isfinite(positions).all():
        return {
            "gt_rms_radius": float("nan"),
            "ate_normalized_by_gt_rms_radius": float("nan"),
        }
    centered = positions - positions.mean(axis=0)
    radius = float(np.sqrt(np.mean(np.sum(centered**2, axis=1))))
    normalized = (
        100.0 * float(ate) / radius
        if np.isfinite(ate) and radius > MIN_GT_RMS_RADIUS
        else float("nan")
    )
    return {"gt_rms_radius": radius, "ate_normalized_by_gt_rms_radius": normalized}


def compute_trajectory_metrics(pred_c2w, gt_c2w, protocol="spatialbench"):
    nan_result = {
        k: float("nan")
        for k in [
            "ate",
            "ate_normalized_by_path_length",
            "gt_rms_radius",
            "ate_normalized_by_gt_rms_radius",
            "rpe_t",
            "rpe_r",
        ]
    }
    pp = np.asarray(pred_c2w)
    gg = np.asarray(gt_c2w)
    N = len(pred_c2w)
    if N >= 2:
        p_t = pp[:, :3, 3].astype(np.float64)
        g_t = gg[:, :3, 3].astype(np.float64)
        print(
            f"[metric:trajectory] pred_c2w shape={pp.shape} dtype={pp.dtype} | "
            f"gt_c2w shape={gg.shape} dtype={gg.dtype} | N={N} | "
            f"pred t min/max/mean={p_t.min():.6g}/{p_t.max():.6g}/{p_t.mean():.6g} | "
            f"gt t min/max/mean={g_t.min():.6g}/{g_t.max():.6g}/{g_t.mean():.6g}"
        )
    else:
        print(
            f"[metric:trajectory] pred_c2w shape={pp.shape} dtype={pp.dtype} | "
            f"gt_c2w shape={gg.shape} dtype={gg.dtype} | N={N} (skip, N<2)"
        )

    if N < 2:
        return nan_result

    try:
        import copy
        from evo.core.trajectory import PosePath3D, PoseTrajectory3D
        from evo.core import metrics
        from evo.core.metrics import PoseRelation, StatisticsType, Unit

        if protocol == "lingbot_map":
            import evo.main_ape as main_ape
            import evo.main_rpe as main_rpe

            timestamps = np.arange(N, dtype=np.float64)
            traj_pred = PoseTrajectory3D(
                poses_se3=_c2w_to_se3_list(pred_c2w), timestamps=timestamps
            )
            traj_gt = PoseTrajectory3D(
                poses_se3=_c2w_to_se3_list(gt_c2w), timestamps=timestamps
            )

            # Match LingBot-Map benchmark/evaluation/trajectory.py exactly.
            traj_pred_aligned = copy.deepcopy(traj_pred)
            traj_pred_aligned.align(traj_gt, correct_scale=True)
            ate_result = main_ape.ape(
                traj_gt,
                traj_pred_aligned,
                est_name="traj",
                pose_relation=PoseRelation.translation_part,
                align=False,
                correct_scale=False,
            )
            ate = ate_result.stats["rmse"]
            rpe_t_result = main_rpe.rpe(
                traj_gt,
                traj_pred,
                est_name="traj",
                pose_relation=PoseRelation.translation_part,
                align=True,
                correct_scale=True,
                delta=1,
                delta_unit=Unit.frames,
                rel_delta_tol=0.01,
                all_pairs=True,
            )
            rpe_r_result = main_rpe.rpe(
                traj_gt,
                traj_pred,
                est_name="traj",
                pose_relation=PoseRelation.rotation_angle_deg,
                align=True,
                correct_scale=True,
                delta=1,
                delta_unit=Unit.frames,
                rel_delta_tol=0.01,
                all_pairs=True,
            )
            rpe_t = rpe_t_result.stats["rmse"]
            rpe_r = rpe_r_result.stats["rmse"]
        elif protocol == "spatialbench":
            traj_pred = PosePath3D(poses_se3=_c2w_to_se3_list(pred_c2w))
            traj_gt = PosePath3D(poses_se3=_c2w_to_se3_list(gt_c2w))

            traj_pred_aligned = copy.deepcopy(traj_pred)
            traj_pred_aligned.align(traj_gt, correct_scale=True)

            ape_metric = metrics.APE(PoseRelation.translation_part)
            ape_metric.process_data((traj_gt, traj_pred_aligned))
            ate = ape_metric.get_statistic(StatisticsType.rmse)

            rpe_t_metric = metrics.RPE(
                PoseRelation.translation_part,
                delta=1,
                delta_unit=Unit.frames,
                all_pairs=False,
            )
            rpe_t_metric.process_data((traj_gt, traj_pred_aligned))
            rpe_t = rpe_t_metric.get_statistic(StatisticsType.mean)

            rpe_r_metric = metrics.RPE(
                PoseRelation.rotation_angle_deg,
                delta=1,
                delta_unit=Unit.frames,
                all_pairs=False,
            )
            rpe_r_metric.process_data((traj_gt, traj_pred_aligned))
            rpe_r = rpe_r_metric.get_statistic(StatisticsType.mean)
        else:
            raise ValueError(f"unknown trajectory metric protocol: {protocol!r}")

        gt_positions = np.asarray(gt_c2w, dtype=np.float64)[:, :3, 3]
        gt_path_length = float(
            np.linalg.norm(np.diff(gt_positions, axis=0), axis=1).sum()
        )
        ate_normalized_by_path_length = (
            float(ate) / gt_path_length
            if np.isfinite(gt_path_length) and gt_path_length > 1e-10
            else float("nan")
        )

        return {
            "ate": float(ate),
            "ate_normalized_by_path_length": ate_normalized_by_path_length,
            **normalize_ate_by_gt_rms_radius(ate, gt_c2w),
            "rpe_t": float(rpe_t),
            "rpe_r": float(rpe_r),
        }
    except ImportError:
        return _compute_trajectory_metrics_numpy(pred_c2w, gt_c2w, protocol=protocol)
    except Exception:
        return _compute_trajectory_metrics_numpy(pred_c2w, gt_c2w, protocol=protocol)


def _compute_trajectory_metrics_numpy(pred_c2w, gt_c2w, protocol="spatialbench"):
    nan_result = {
        k: float("nan")
        for k in [
            "ate",
            "ate_normalized_by_path_length",
            "gt_rms_radius",
            "ate_normalized_by_gt_rms_radius",
            "rpe_t",
            "rpe_r",
        ]
    }
    N = len(pred_c2w)
    if N < 2:
        return nan_result

    try:
        pred_pos = pred_c2w[:, :3, 3].astype(np.float64)
        gt_pos = gt_c2w[:, :3, 3].astype(np.float64)

        pred, gt = pred_pos, gt_pos
        mu_p, mu_g = pred.mean(0), gt.mean(0)
        pc, gc = pred - mu_p, gt - mu_g
        H = pc.T @ gc / N
        U, D, Vt = np.linalg.svd(H)
        d = np.linalg.det(Vt.T @ U.T)
        S = np.diag([1.0, 1.0, np.sign(d)])
        R_align = Vt.T @ S @ U.T
        var_p = np.sum(pc**2) / N
        s = np.trace(np.diag(D) @ S) / max(var_p, 1e-10)
        t_align = mu_g - s * R_align @ mu_p

        pred_64 = pred_c2w.astype(np.float64)
        aligned = np.zeros_like(pred_64)
        for i in range(N):
            aligned[i, :3, :3] = R_align @ pred_64[i, :3, :3]
            aligned[i, :3, 3] = s * R_align @ pred_64[i, :3, 3] + t_align

        ate = float(np.sqrt(np.mean(np.sum((aligned[:, :3, 3] - gt_pos) ** 2, axis=1))))
        gt_path_length = float(np.linalg.norm(np.diff(gt_pos, axis=0), axis=1).sum())
        ate_normalized_by_path_length = (
            ate / gt_path_length
            if np.isfinite(gt_path_length) and gt_path_length > 1e-10
            else float("nan")
        )

        def to_44(m34):
            m44 = np.zeros((m34.shape[0], 4, 4), dtype=np.float64)
            m44[:, :3, :] = m34
            m44[:, 3, 3] = 1.0
            return m44

        a44 = to_44(aligned)
        g44 = to_44(gt_c2w.astype(np.float64))
        rpe_t_list, rpe_r_list = [], []
        for i in range(N - 1):
            rel_p = np.linalg.inv(a44[i]) @ a44[i + 1]
            rel_g = np.linalg.inv(g44[i]) @ g44[i + 1]
            rpe = np.linalg.inv(rel_g) @ rel_p
            rpe_t_list.append(np.linalg.norm(rpe[:3, 3]))
            cos_a = np.clip((np.trace(rpe[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)
            rpe_r_list.append(float(np.degrees(np.arccos(cos_a))))

        return {
            "ate": ate,
            "ate_normalized_by_path_length": ate_normalized_by_path_length,
            **normalize_ate_by_gt_rms_radius(ate, gt_c2w),
            "rpe_t": float(
                np.sqrt(np.mean(np.square(rpe_t_list)))
                if protocol == "lingbot_map"
                else np.mean(rpe_t_list)
            ),
            "rpe_r": float(
                np.sqrt(np.mean(np.square(rpe_r_list)))
                if protocol == "lingbot_map"
                else np.mean(rpe_r_list)
            ),
        }
    except Exception:
        return nan_result
