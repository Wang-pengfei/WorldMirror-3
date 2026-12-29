"""Score one Delta3R scene and isolate point-cloud processing in a worker."""

from __future__ import annotations
import os
import pickle
import signal
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Optional, Sequence
import numpy as np
from .bridge import _inv_se3
from .spatialbench_metrics import (
    compute_depth_metrics,
    compute_pointcloud_metrics,
    compute_pose_metrics,
    compute_tgm_metric,
    compute_trajectory_metrics,
    fuse_depth_to_pointcloud,
    get_pointcloud_eval_params,
    get_pointcloud_fusion_params,
    procrustes_alignment,
)

ALL_EVAL_METRICS = ("depth", "tgm", "pose", "trajectory", "pointcloud")


class SpatialBenchMetricTimeout(TimeoutError):
    """Raised when one scene/modality exceeds its evaluation deadline."""

    def __init__(self, metric, timeout_s):
        self.metric = str(metric)
        self.timeout_s = float(timeout_s)
        super().__init__(
            f"SpatialBench {self.metric} metric exceeded {self.timeout_s:.1f}s"
        )


def _metric_timeout_s(metric):
    specific = os.environ.get(f"SB_{metric.upper()}_TIMEOUT_SEC")
    if specific not in (None, ""):
        return float(specific)
    return float(os.environ.get("SB_METRIC_TIMEOUT_SEC", "900"))


@contextmanager
def _metric_deadline(metric, timeout_s):
    """Bound CPU metric work without terminating the training rank.

    SpatialBench validation runs in the Python main thread on Linux, where a
    real-time interval timer can interrupt Python/NumPy metric code. Native
    point-cloud work remains protected by its stronger subprocess timeout.
    """
    if (
        timeout_s <= 0
        or threading.current_thread() is not threading.main_thread()
        or (not hasattr(signal, "setitimer"))
    ):
        yield
        return

    def handle_timeout(_signum, _frame):
        raise SpatialBenchMetricTimeout(metric, timeout_s)

    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)
    previous_remaining = float(previous_timer[0])
    if previous_remaining > 0 and previous_remaining <= timeout_s:
        yield
        return
    started = time.monotonic()
    signal.signal(signal.SIGALRM, handle_timeout)
    signal.setitimer(signal.ITIMER_REAL, timeout_s)
    try:
        yield
    finally:
        elapsed = time.monotonic() - started
        restored_remaining = (
            max(1e-06, previous_remaining - elapsed) if previous_remaining > 0 else 0.0
        )
        signal.setitimer(
            signal.ITIMER_REAL, restored_remaining, float(previous_timer[1])
        )
        signal.signal(signal.SIGALRM, previous_handler)


def _run_metric_guarded(scene, metric, status, function):
    """Run one modality and convert timeout/failure into a skipped result."""
    timeout_s = _metric_timeout_s(metric)
    started = time.monotonic()
    try:
        with _metric_deadline(metric, timeout_s):
            value = function()
    except SpatialBenchMetricTimeout as exc:
        if exc.metric != metric:
            raise
        elapsed = time.monotonic() - started
        status[metric] = {
            "status": "timeout",
            "elapsed_s": round(elapsed, 4),
            "timeout_s": timeout_s,
            "message": str(exc),
        }
        print(
            f"[metric:{metric}] TIMEOUT scene={scene['scene_id']} after {elapsed:.1f}s; skipping modality",
            flush=True,
        )
        return None
    except Exception as exc:
        if os.environ.get("SB_METRIC_SKIP_ERRORS", "1") == "0":
            raise
        elapsed = time.monotonic() - started
        status[metric] = {
            "status": "error",
            "elapsed_s": round(elapsed, 4),
            "error_type": type(exc).__name__,
            "message": str(exc),
        }
        print(
            f"[metric:{metric}] ERROR scene={scene['scene_id']} {type(exc).__name__}: {exc}; skipping modality",
            flush=True,
        )
        return None
    elapsed = time.monotonic() - started
    status[metric] = {"status": "ok", "elapsed_s": round(elapsed, 4)}
    return value


def _scene_pointcloud_max_depth(gt_depth, valid_mask, factor=None):
    """Derive a finite TSDF depth truncation from this scene's GT depth.

    SpatialBench's historical per-dataset defaults include effectively
    unbounded values (for example 1e6 for 7Scenes).  Those are unsafe when an
    early-training pose-derived scale expands predicted depth: Open3D can then
    build an enormous sparse TSDF volume.  A small margin over the largest
    valid GT depth preserves the scene's observable range while bounding work.
    """
    factor = float(
        factor
        if factor is not None
        else os.environ.get("SB_PC_MAX_DEPTH_FACTOR", "1.05")
    )
    depth = np.asarray(gt_depth)
    mask = np.asarray(valid_mask, dtype=bool)
    valid = mask & np.isfinite(depth) & (depth > 1e-06)
    if not valid.any():
        return float(os.environ.get("SB_PC_MAX_DEPTH_FALLBACK", "10.0"))
    max_depth = float(np.max(depth[valid])) * max(factor, 1.0)
    return max(max_depth, 0.001)


def _pointcloud_scene_timeout_s(scene):
    """Return a bounded TSDF timeout that scales with scene length.

    A fixed 180-second timeout is enough for normal scenes but truncates CPU
    Open3D fusion for 7Scenes dense sequences with up to 1000 frames.  Keep
    the historical floor, allow a small per-frame budget, and retain an
    explicit environment override for reproducibility.
    """
    configured = os.environ.get("SB_PC_SCENE_TIMEOUT_SEC")
    if configured not in (None, ""):
        return float(configured)
    if str(scene.get("source_dataset", "")).lower() != "7scenes":
        return 900.0
    frame_indices = scene.get("frame_indices")
    frame_count = len(frame_indices) if frame_indices is not None else 0
    if not frame_count:
        depth = scene.get("depth")
        frame_count = len(depth) if depth is not None else 0
    per_frame = float(os.environ.get("SB_PC_7SCENES_TIMEOUT_PER_FRAME_SEC", "9.0"))
    maximum = float(os.environ.get("SB_PC_7SCENES_TIMEOUT_MAX_SEC", "900"))
    return max(180.0, min(maximum, frame_count * per_frame))


def _save_npy(path, value):
    value = value.detach().cpu().numpy() if hasattr(value, "detach") else value
    np.save(path, np.ascontiguousarray(np.asarray(value)), allow_pickle=False)


def _pointcloud_worker_rgb8(images):
    """Match worker-side TSDF RGB conversion before temporary NPY staging."""
    images = images.detach().cpu().numpy() if hasattr(images, "detach") else images
    images = np.asarray(images)
    if images.dtype == np.uint8:
        return np.ascontiguousarray(images)
    scale = 255.0 if float(np.nanmax(images)) <= 1.5 else 1.0
    return np.ascontiguousarray(np.clip(images * scale, 0.0, 255.0).astype(np.uint8))


def _run_pointcloud_eval_isolated(
    *,
    scene,
    predictions,
    pred_depth_scaled,
    aligned_poses,
    gt_mesh_path,
    pc_params,
    max_depth,
    attempt_name,
    status_out=None,
):
    """Run Open3D/TSDF work in an exec'ed child process.

    Open3D failures are native failures and cannot be caught by Python
    ``try/except``.  Using a fresh interpreter also avoids forking the live
    CUDA/DDP process.  Large arrays are exchanged through local ``.npy`` files
    (memory-mapped by the worker), so the parent is protected from SIGSEGV,
    SIGABRT, and per-scene timeouts.
    """
    timeout_s = _pointcloud_scene_timeout_s(scene)
    tmp_root = os.environ.get("SB_PC_TMPDIR", "/tmp")
    scene_id = str(scene.get("scene_id", "scene")).replace("/", "_")
    with tempfile.TemporaryDirectory(
        prefix=f"sb_pc_{scene_id[:48]}_", dir=tmp_root
    ) as tmp:
        tmp_path = Path(tmp)
        rgb_staging = os.environ.get("SB_PC_RGB_STAGING", "float32").strip().lower()
        if rgb_staging not in {"uint8", "float32"}:
            raise ValueError(
                f"SB_PC_RGB_STAGING must be uint8 or float32, got {rgb_staging!r}"
            )
        images_raw = (
            _pointcloud_worker_rgb8(scene["images_raw"])
            if rgb_staging == "uint8"
            else scene["images_raw"]
        )
        arrays = {
            "pred_depth": pred_depth_scaled,
            "gt_poses": scene["extrinsic"],
            "gt_intrinsic": scene["intrinsic"],
            "images_raw": images_raw,
        }
        if aligned_poses is not None:
            arrays["aligned_poses"] = aligned_poses
            arrays["pred_intrinsic"] = predictions.get(
                "pred_intrinsic", scene["intrinsic"]
            )
        array_paths = {}
        for name, value in arrays.items():
            path = tmp_path / f"{name}.npy"
            _save_npy(path, value)
            array_paths[name] = str(path)
        result_path = tmp_path / "result.pkl"
        manifest = {
            "scene_id": str(scene.get("scene_id", "scene")),
            "source_dataset": str(scene.get("source_dataset", "")),
            "gt_mesh_path": str(gt_mesh_path),
            "max_depth": None if max_depth is None else float(max_depth),
            "attempt_name": str(attempt_name),
            "rgb_staging": rgb_staging,
            "random_seed": (
                int(os.environ["SB_PC_RANDOM_SEED"])
                if os.environ.get("SB_PC_RANDOM_SEED", "").strip()
                else None
            ),
            "pc_params": dict(pc_params),
            "array_paths": array_paths,
            "result_path": str(result_path),
        }
        manifest_path = tmp_path / "manifest.pkl"
        with manifest_path.open("wb") as handle:
            pickle.dump(manifest, handle, protocol=pickle.HIGHEST_PROTOCOL)
        env = os.environ.copy()
        env["BENCHMARK_PC_WORKERS"] = env.get(
            "SB_PC_WORKERS", env.get("BENCHMARK_PC_WORKERS", "1")
        )
        env["OMP_NUM_THREADS"] = env.get(
            "SB_PC_OMP_NUM_THREADS", env.get("OMP_NUM_THREADS", "1")
        )
        env["OPENBLAS_NUM_THREADS"] = env.get(
            "SB_PC_OPENBLAS_NUM_THREADS", env.get("OPENBLAS_NUM_THREADS", "1")
        )
        env["MKL_NUM_THREADS"] = env.get(
            "SB_PC_MKL_NUM_THREADS", env.get("MKL_NUM_THREADS", "1")
        )
        env["NUMEXPR_NUM_THREADS"] = env.get(
            "SB_PC_NUMEXPR_NUM_THREADS", env.get("NUMEXPR_NUM_THREADS", "1")
        )
        cmd = [
            sys.executable,
            "-m",
            "wm_common.evaluation.pointcloud_worker",
            str(manifest_path),
        ]
        print(
            f"[pointcloud:isolate] scene={manifest['scene_id']} attempt={attempt_name} max_depth={('official' if max_depth is None else f'{max_depth:.6g}')} timeout={timeout_s:.0f}s",
            flush=True,
        )
        try:
            completed = subprocess.run(cmd, env=env, timeout=timeout_s, check=False)
        except subprocess.TimeoutExpired:
            if status_out is not None:
                status_out.update(
                    status="timeout", timeout_s=timeout_s, attempt=str(attempt_name)
                )
            print(
                f"[pointcloud:isolate] TIMEOUT scene={manifest['scene_id']} attempt={attempt_name} after {timeout_s:.0f}s; skipping pointcloud metrics",
                flush=True,
            )
            return None
        if completed.returncode != 0 or not result_path.is_file():
            if status_out is not None:
                status_out.update(
                    status="error",
                    returncode=int(completed.returncode),
                    attempt=str(attempt_name),
                )
            print(
                f"[pointcloud:isolate] FAILED scene={manifest['scene_id']} attempt={attempt_name} returncode={completed.returncode}; skipping pointcloud metrics",
                flush=True,
            )
            return None
        with result_path.open("rb") as handle:
            if status_out is not None:
                status_out.update(status="ok", attempt=str(attempt_name))
            return pickle.load(handle)


def normalize_gt_poses_delta3r(scene: Dict) -> np.ndarray:
    """Delta3R GT pose normalization follows the upstream SpatialBench adapter:
    cam_align first-frame + point
    cloud avg-distance scale normalization, then return w2c (N, 3, 4).

    Kept in-tree so we do not need to import SpatialBench's adapter code
    directly.
    """
    gt_c2w = scene["extrinsic"]
    N = gt_c2w.shape[0]
    c2w_44 = np.zeros((N, 4, 4), dtype=np.float64)
    c2w_44[:, :3, :] = gt_c2w
    c2w_44[:, 3, 3] = 1.0
    c2w0_inv = _inv_se3(c2w_44[0])
    c2w_aligned = np.matmul(c2w0_inv, c2w_44)
    depth = scene.get("depth")
    intrinsic = scene.get("intrinsic")
    norm_factor = 1.0
    if depth is not None and intrinsic is not None:
        all_pts = []
        all_valid = []
        for i in range(N):
            H, W = depth[i].shape
            fx, fy = (intrinsic[i, 0, 0], intrinsic[i, 1, 1])
            cx, cy = (intrinsic[i, 0, 2], intrinsic[i, 1, 2])
            u, v = np.meshgrid(np.arange(W), np.arange(H))
            z = depth[i].astype(np.float64)
            x_cam = (u - cx) * z / fx
            y_cam = (v - cy) * z / fy
            X_cam = np.stack([x_cam, y_cam, z], axis=-1)
            valid = (z > 0) & np.isfinite(z)
            R = c2w_aligned[i, :3, :3]
            t = c2w_aligned[i, :3, 3]
            X_world = np.einsum("ij,hwj->hwi", R, X_cam) + t
            all_pts.append(X_world.reshape(-1, 3))
            all_valid.append(valid.reshape(-1))
        all_pts = np.concatenate(all_pts, axis=0)
        all_valid = np.concatenate(all_valid, axis=0)
        if all_valid.any():
            all_pts[~all_valid] = np.nan
            dis = np.linalg.norm(all_pts, ord=2, axis=-1)
            nf = np.nanmean(dis)
            if np.isfinite(nf) and nf > 1e-08:
                norm_factor = nf
    c2w_aligned[:, :3, 3] /= norm_factor
    w2c = _inv_se3(c2w_aligned)
    return w2c[:, :3, :4].astype(np.float32)


def evaluate_spatialbench_scene(
    scene: Dict,
    predictions: Dict,
    depth_alignment: str = "median",
    eval_metrics: Optional[Sequence[str]] = None,
    gt_mesh_path: Optional[str] = None,
    supports_metric_depth: bool = False,
    normalize_gt_poses_fn=normalize_gt_poses_delta3r,
    adapter_name: str = "delta3r",
    trajectory_protocol: str = "spatialbench",
):
    """Evaluate a single scene, mirroring SpatialBench ``evaluate_scene``.

    Args:
        scene: ``BenchmarkDataset``-shaped dict. Required keys:
            ``scene_id`` (str), ``source_dataset`` (str), ``tags`` (dict),
            ``frame_indices`` (list[int]),
            ``depth`` (N,H,W) f32, ``extrinsic`` (N,3,4) c2w f32,
            ``intrinsic`` (N,3,3) f32, ``valid_mask`` (N,H,W) bool,
            ``images_raw`` (N,3,H,W) f32 in [0,1] (only needed for
            pointcloud fusion).
        predictions: SpatialBench-adapter-shaped dict. Optional keys:
            ``pred_depth`` (N,H,W) f32,
            ``pred_pose`` (N,3,4) c2w f32 (already first-frame-aligned),
            ``w2c_extrinsics`` (N,3,4) w2c f32 (first-frame-aligned),
            ``pred_intrinsic`` (N,3,3) f32,
            ``pred_pointcloud`` (M,3) f32.
        depth_alignment: ``"median"`` or ``"lstsq"``.
        eval_metrics: subset of :data:`ALL_EVAL_METRICS`. ``None`` = all.
        gt_mesh_path: path to GT .ply. When ``None``, pointcloud is skipped.
        supports_metric_depth: whether the model outputs metric depth.
        normalize_gt_poses_fn: callable(scene) -> (N,3,4) w2c numpy.
        adapter_name: only used for the ``amb3r`` raw-depth exception; you
            can pass ``"delta3r"`` here for all Delta3R cases.
        trajectory_protocol: ``"spatialbench"`` for the package's historical
            trajectory metric, or ``"lingbot_map"`` for the official
            LingBot-Map Oxford ATE/RPE protocol (RMSE + per-call Sim(3)).

    Returns:
        (result_dict, eval_timing_dict) exactly as in SpatialBench.
    """
    if eval_metrics is None:
        eval_metrics = list(ALL_EVAL_METRICS)
    eval_metrics = set(eval_metrics)
    result = {
        "scene_id": scene["scene_id"],
        "source_dataset": scene["source_dataset"],
        "tags": scene["tags"],
        "num_frames": len(scene["frame_indices"]),
    }
    eval_timing = {}
    metric_status = {}
    gt_depth = scene["depth"]
    gt_poses = scene["extrinsic"]
    gt_intrinsic = scene["intrinsic"]
    valid_mask = scene["valid_mask"]
    N = len(gt_depth)
    t_depth = time.time()
    need_depth = "depth" in eval_metrics
    need_tgm = "tgm" in eval_metrics
    if (need_depth or need_tgm) and "pred_depth" in predictions:
        pred_depth = predictions["pred_depth"]
        all_pred_valid = []
        all_gt_valid = []
        for i in range(N):
            frame_mask = valid_mask[i]
            if not frame_mask.any():
                continue
            all_pred_valid.append(pred_depth[i][frame_mask])
            all_gt_valid.append(gt_depth[i][frame_mask])
        if all_pred_valid:
            cat_pred = np.concatenate(all_pred_valid)
            cat_gt = np.concatenate(all_gt_valid)
            global_mask = np.ones(len(cat_gt), dtype=bool)
            if need_depth and supports_metric_depth:
                value = _run_metric_guarded(
                    scene,
                    "depth_metric",
                    metric_status,
                    lambda: compute_depth_metrics(cat_pred, cat_gt, global_mask),
                )
                if value is not None:
                    result["depth_metric"] = value
            if depth_alignment == "lstsq":
                A = np.stack([cat_pred, np.ones_like(cat_pred)], axis=1)
                res = np.linalg.lstsq(A, cat_gt, rcond=None)
                s_align, t_align = (float(res[0][0]), float(res[0][1]))
                aligned_pred = cat_pred * s_align + t_align
                pred_depth_aligned = pred_depth * s_align + t_align
            else:
                s_align = float(np.median(cat_gt) / (np.median(cat_pred) + 1e-08))
                aligned_pred = cat_pred * s_align
                pred_depth_aligned = pred_depth * s_align
            if need_depth:
                value = _run_metric_guarded(
                    scene,
                    "depth",
                    metric_status,
                    lambda: compute_depth_metrics(aligned_pred, cat_gt, global_mask),
                )
                if value is not None:
                    result["depth"] = value
            if need_tgm:
                value = _run_metric_guarded(
                    scene,
                    "tgm",
                    metric_status,
                    lambda: compute_tgm_metric(
                        pred_depth_aligned, gt_depth, valid_mask
                    ),
                )
                if value is not None:
                    result["tgm"] = value
    eval_timing["depth_eval"] = round(time.time() - t_depth, 4)
    t_pose = time.time()
    if (
        "pose" in eval_metrics or "trajectory" in eval_metrics
    ) and "pred_pose" in predictions:
        pred_w2c = predictions["w2c_extrinsics"]
        pose_metrics = _run_metric_guarded(
            scene,
            "pose",
            metric_status,
            lambda: compute_pose_metrics(pred_w2c, normalize_gt_poses_fn(scene)),
        )
        if pose_metrics is not None:
            result["camera"] = pose_metrics
        if "trajectory" in eval_metrics:
            pred_c2w = predictions["pred_pose"]
            traj_metrics = _run_metric_guarded(
                scene,
                "trajectory",
                metric_status,
                lambda: compute_trajectory_metrics(
                    pred_c2w, gt_poses, protocol=trajectory_protocol
                ),
            )
            if traj_metrics is not None:
                result["trajectory"] = traj_metrics
    eval_timing["pose_eval"] = round(time.time() - t_pose, 4)
    t_pc = time.time()
    if "pointcloud" in eval_metrics and gt_mesh_path is not None:

        def load_gt_pointcloud_from_mesh(path, num_points=1000000, seed=0):
            """Standalone copy of SpatialBench's GT mesh loader.

            Reading a triangle mesh with ``read_point_cloud`` only returns
            mesh vertices and is not equivalent to the official protocol,
            which uniformly samples one million surface points.
            """
            import open3d as o3d

            mesh = o3d.io.read_triangle_mesh(str(path))
            if len(mesh.triangles) > 0:
                if seed is not None:
                    o3d.utility.random.seed(int(seed))
                pcd = mesh.sample_points_uniformly(number_of_points=num_points)
                pts = np.asarray(pcd.points, dtype=np.float32)
            else:
                pts = np.asarray(mesh.vertices, dtype=np.float32)
                if pts.shape[0] == 0:
                    pcd = o3d.io.read_point_cloud(str(path))
                    pts = np.asarray(pcd.points, dtype=np.float32)
                if pts.shape[0] > num_points:
                    rng = np.random.RandomState(seed)
                    idx = rng.choice(pts.shape[0], num_points, replace=False)
                    pts = pts[idx]
            return np.ascontiguousarray(pts, dtype=np.float32)

        images_raw = scene["images_raw"]
        pc_params = get_pointcloud_eval_params(scene.get("source_dataset"))
        if "pred_depth" in predictions:
            if adapter_name.lower() == "amb3r" and "pred_depth_raw" in predictions:
                pred_depth = predictions["pred_depth_raw"]
            else:
                pred_depth = predictions["pred_depth"]
            if "pred_pose" in predictions:
                _, sim3 = procrustes_alignment(predictions["pred_pose"], gt_poses)
                scale = sim3["s"]
            else:
                valid_flat = valid_mask & (pred_depth > 1e-06) & np.isfinite(pred_depth)
                scale = (
                    float(
                        np.median(gt_depth[valid_flat])
                        / (np.median(pred_depth[valid_flat]) + 1e-08)
                    )
                    if valid_flat.any()
                    else 1.0
                )
            pred_depth_scaled = pred_depth * scale
            aligned_poses = None
            if "pred_pose" in predictions:
                pred_intrinsic = predictions.get("pred_intrinsic", gt_intrinsic)
                s_sim = float(sim3["s"])
                R_sim = sim3["R"].astype(np.float32)
                t_sim = sim3["t"].astype(np.float32)
                pred_poses = np.asarray(predictions["pred_pose"], dtype=np.float32)
                aligned_poses = np.zeros_like(pred_poses)
                aligned_poses[:, :3, :3] = np.einsum(
                    "ij,njk->nik", R_sim, pred_poses[:, :3, :3]
                )
                aligned_poses[:, :3, 3] = (
                    s_sim * (pred_poses[:, :3, 3] @ R_sim.T) + t_sim
                )
            isolate = os.environ.get("SB_PC_ISOLATE", "1") != "0"
            if isolate:
                pointcloud_status = {}
                pc_result = _run_pointcloud_eval_isolated(
                    scene=scene,
                    predictions=predictions,
                    pred_depth_scaled=pred_depth_scaled,
                    aligned_poses=aligned_poses,
                    gt_mesh_path=gt_mesh_path,
                    pc_params=pc_params,
                    max_depth=None,
                    attempt_name="official",
                    status_out=pointcloud_status,
                )
                if (
                    pc_result is None
                    and pointcloud_status.get("status") != "timeout"
                    and (os.environ.get("SB_PC_RETRY_SAFE", "0") != "0")
                ):
                    safe_max_depth = _scene_pointcloud_max_depth(gt_depth, valid_mask)
                    print(
                        f"[pointcloud:isolate] RETRY_SAFE scene={scene['scene_id']} gt_max_depth={safe_max_depth:.6g}; fallback metrics are diagnostic and not official-parity",
                        flush=True,
                    )
                    safe_pc_result = _run_pointcloud_eval_isolated(
                        scene=scene,
                        predictions=predictions,
                        pred_depth_scaled=pred_depth_scaled,
                        aligned_poses=aligned_poses,
                        gt_mesh_path=gt_mesh_path,
                        pc_params=pc_params,
                        max_depth=safe_max_depth,
                        attempt_name="safe_gt_depth",
                        status_out=pointcloud_status,
                    )
                    if (
                        safe_pc_result is not None
                        and os.environ.get("SB_PC_ACCEPT_SAFE_RETRY_METRICS", "0")
                        == "1"
                    ):
                        print(
                            f"[pointcloud:isolate] ACCEPT_SAFE_RETRY scene={scene['scene_id']}; official parity is disabled for this scene",
                            flush=True,
                        )
                        pc_result = safe_pc_result
                    elif safe_pc_result is not None:
                        print(
                            f"[pointcloud:isolate] SAFE_RETRY_DIAGNOSTIC_ONLY scene={scene['scene_id']}; not adding fallback values to official summary",
                            flush=True,
                        )
                if pc_result is not None:
                    result.update(pc_result)
                metric_status["pointcloud"] = pointcloud_status or {"status": "skipped"}
            else:
                official_max_depth = get_pointcloud_fusion_params(
                    scene.get("source_dataset")
                )["max_depth"]
                gt_pc = load_gt_pointcloud_from_mesh(gt_mesh_path)
                print(
                    f"[pointcloud] GT mesh={gt_mesh_path} | gt_pc n={len(gt_pc)} | max_depth={official_max_depth:.6g} (official)",
                    flush=True,
                )
                if len(gt_pc) > 0:
                    pc_gt_pose = fuse_depth_to_pointcloud(
                        pred_depth_scaled,
                        gt_poses,
                        gt_intrinsic,
                        images_raw,
                        source_dataset=scene.get("source_dataset"),
                    )
                    if len(pc_gt_pose) > 0:
                        result["pointcloud_gt_pose"] = compute_pointcloud_metrics(
                            pc_gt_pose, gt_pc, **pc_params
                        )
                    if aligned_poses is not None:
                        pc_pred_pose = fuse_depth_to_pointcloud(
                            pred_depth_scaled,
                            aligned_poses,
                            pred_intrinsic,
                            images_raw,
                            source_dataset=scene.get("source_dataset"),
                        )
                        if len(pc_pred_pose) > 0:
                            result["pointcloud_pred_pose"] = compute_pointcloud_metrics(
                                pc_pred_pose, gt_pc, **pc_params
                            )
    eval_timing["pointcloud_eval"] = round(time.time() - t_pc, 4)
    eval_timing["eval_total"] = round(
        eval_timing["depth_eval"]
        + eval_timing["pose_eval"]
        + eval_timing["pointcloud_eval"],
        4,
    )
    result["metric_status"] = metric_status
    return (result, eval_timing)
