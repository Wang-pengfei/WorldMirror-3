from __future__ import annotations
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import time
import numpy as np
import torch
from .chunk_infer import run_chunked_inference
from .chunker import ChunkSpec
from .sim3 import Sim3
from .window import (
    WindowAlignConfig,
    estimate_pairwise_window_sim3,
    _stitch_later_window_owned,
)


@dataclass
class WindowLoopSim3Config:
    keyframe_stride: int = 4
    min_frame_separation: int = 80
    retrieval_top_k: int = 5
    retrieval_score_threshold: float = 0.65
    max_candidates: int = 40
    max_reinfer_candidates: int = 10
    loop_chunk_size: int = 10
    min_feature_inliers: int = 20
    max_normalized_point_error: float = 0.05
    min_geometry_inlier_ratio: float = 0.5
    loop_weight: float = 1.0
    max_graph_evaluations: int = 1000


def historical_candidates(descriptors, frame_ids, owners, cfg):
    descriptors = np.asarray(descriptors, dtype=np.float32)
    descriptors = descriptors / np.maximum(
        np.linalg.norm(descriptors, axis=1, keepdims=True), 1e-08
    )
    ids = np.asarray(frame_ids)
    scores = descriptors @ descriptors.T
    eligible = ids[:, None] - ids[None, :] >= cfg.min_frame_separation
    eligible &= owners[ids, None] != owners[ids][None, :]
    scores[~eligible] = -np.inf
    candidates = []
    for row in range(len(ids)):
        order = np.argsort(-scores[row])[: cfg.retrieval_top_k]
        for col in order:
            if scores[row, col] > cfg.retrieval_score_threshold:
                candidates.append(
                    {
                        "src": int(ids[row]),
                        "dst": int(ids[col]),
                        "score": float(scores[row, col]),
                    }
                )
    selected = []
    pairs = set()
    for candidate in sorted(candidates, key=lambda c: -c["score"]):
        pair = (int(owners[candidate["src"]]), int(owners[candidate["dst"]]))
        if pair not in pairs:
            pairs.add(pair)
            selected.append(candidate)
        if len(selected) >= cfg.max_candidates:
            break
    return selected


def retrieve(owners, cfg, frame_cls):
    if frame_cls is None:
        raise ValueError("Run window inference with collect_cls=True for CLS retrieval")
    ids = list(range(0, len(owners), cfg.keyframe_stride))
    if ids[-1] != len(owners) - 1:
        ids.append(len(owners) - 1)
    descriptors = frame_cls[ids].numpy()
    return historical_candidates(descriptors, ids, owners, cfg), len(ids)


def feature_matches(images, source, destination):
    import cv2

    gray = [
        cv2.cvtColor(
            images[i].permute(1, 2, 0).mul(255).round().byte().numpy(),
            cv2.COLOR_RGB2GRAY,
        )
        for i in (source, destination)
    ]
    detector = cv2.SIFT_create(nfeatures=2000)
    a, da = detector.detectAndCompute(gray[0], None)
    b, db = detector.detectAndCompute(gray[1], None)
    if da is None or db is None or min(len(da), len(db)) < 8:
        return (np.empty((0, 2)), np.empty((0, 2)))
    matches = [
        m
        for m, n in cv2.BFMatcher().knnMatch(da, db, k=2)
        if m.distance < 0.75 * n.distance
    ]
    if len(matches) < 8:
        return (np.empty((0, 2)), np.empty((0, 2)))
    pa = np.float32([a[m.queryIdx].pt for m in matches])
    pb = np.float32([b[m.trainIdx].pt for m in matches])
    try:
        _, mask = cv2.findFundamentalMat(pa, pb, cv2.USAC_MAGSAC, 1.5, 0.999, 5000)
    except cv2.error:
        return (np.empty((0, 2)), np.empty((0, 2)))
    if mask is None:
        return (np.empty((0, 2)), np.empty((0, 2)))
    return (pa[mask.ravel().astype(bool)], pb[mask.ravel().astype(bool)])


def bridge_geometry(bridge, source, destination, pa, pb, cfg):
    points = []
    depths = []
    valid = np.ones(len(pa), dtype=bool)
    for frame, pixels in ((source, pa), (destination, pb)):
        index = bridge.spec.local_index(frame)
        x = np.rint(pixels[:, 0]).astype(int).clip(0, bridge.hw[1] - 1)
        y = np.rint(pixels[:, 1]).astype(int).clip(0, bridge.hw[0] - 1)
        d = bridge.depth[index, y, x].numpy()
        keep = bridge.valid[index, y, x].numpy() & np.isfinite(d) & (d > 0)
        k = bridge.K[index].numpy()
        pose = bridge.c2w[index].numpy()
        rays = np.column_stack(
            (
                (pixels[:, 0] - k[0, 2]) / k[0, 0],
                (pixels[:, 1] - k[1, 2]) / k[1, 1],
                np.ones(len(d)),
            )
        )
        points.append(rays * d[:, None] @ pose[:3, :3].T + pose[:3, 3])
        depths.append(d)
        valid &= keep
    error = np.linalg.norm(points[0] - points[1], axis=1) / np.maximum(
        (depths[0] + depths[1]) / 2, 1e-06
    )
    valid &= np.isfinite(error)
    good = valid & (error < cfg.max_normalized_point_error)
    stats = {
        "feature_inliers": len(pa),
        "geometry_inliers": int(good.sum()),
        "geometry_inlier_ratio": float(good.sum() / max(valid.sum(), 1)),
        "median_normalized_point_error": (
            float(np.median(error[valid])) if valid.any() else None
        ),
    }
    accepted = (
        good.sum() >= cfg.min_feature_inliers
        and stats["geometry_inlier_ratio"] >= cfg.min_geometry_inlier_ratio
    )
    return (bool(accepted), stats)


def solve_window_graph(
    initial,
    edges,
    *,
    loop_weight=1.0,
    max_nfev=1000,
    optimize_scale=True,
    diagnostic_path=None,
):
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix
    from scipy.spatial.transform import Rotation
    import pypose as pp

    initial = np.asarray(initial, dtype=np.float64)
    n = len(initial)
    dof = 7 if optimize_scale else 6
    src = np.asarray([e["source"] for e in edges])
    dst = np.asarray([e["destination"] for e in edges])
    measurements = np.asarray([e["measurement"] for e in edges])
    weights = np.asarray(
        [
            1.0 if e["kind"] == "overlap" else loop_weight * e.get("quality", 1.0)
            for e in edges
        ]
    )
    scales = np.cbrt(np.linalg.det(initial[:, :3, :3]))
    rotations = initial[:, :3, :3] / scales[:, None, None]

    def unpack(x):
        values = np.zeros((n, 7))
        values[1:, :dof] = x.reshape(-1, dof)
        out = initial.copy()
        out[:, :3, :3] = (scales * np.exp(values[:, 6]))[:, None, None] * (
            Rotation.from_rotvec(values[:, 3:6]).as_matrix() @ rotations
        )
        out[:, :3, 3] += values[:, :3]
        return out

    def residual(x):
        poses = unpack(x)
        delta = np.linalg.inv(measurements) @ np.linalg.inv(poses[dst]) @ poses[src]
        scale = np.cbrt(np.linalg.det(delta[:, :3, :3]))
        quaternions = Rotation.from_matrix(
            delta[:, :3, :3] / scale[:, None, None]
        ).as_quat()
        data = np.column_stack((delta[:, :3, 3], quaternions, scale))
        with torch.inference_mode(False), torch.no_grad():
            values = pp.Sim3(torch.from_numpy(data.copy())).Log().tensor().numpy()
        return (values * weights[:, None]).ravel()

    sparsity = lil_matrix((len(edges) * 7, (n - 1) * dof), dtype=int)
    for row, (a, b) in enumerate(zip(src, dst)):
        for node in (a, b):
            if node:
                sparsity[row * 7 : row * 7 + 7, (node - 1) * dof : node * dof] = 1
    x = np.zeros((n - 1) * dof)
    before = float(np.mean(residual(x) ** 2))
    bounds = np.full_like(x, np.inf).reshape(-1, dof)
    if optimize_scale:
        bounds[:, 6] = np.log(4)
    bounds = bounds.ravel()
    result = least_squares(
        residual,
        x,
        jac_sparsity=sparsity.tocsr(),
        bounds=(-bounds, bounds),
        loss="soft_l1",
        f_scale=0.1,
        ftol=1e-08,
        xtol=1e-08,
        gtol=1e-06,
        max_nfev=max_nfev,
        tr_options={"atol": 1e-12, "btol": 1e-12, "maxiter": 1000},
    )
    after = float(np.mean(result.fun**2))
    output = unpack(result.x)
    diagnostics = {
        "solver": "scipy_float64_sparse_Sim3_Log_soft_l1",
        "success": bool(result.success),
        "nfev": result.nfev,
        "initial_mean_squared_residual": before,
        "final_mean_squared_residual": after,
        "optimality": float(result.optimality),
        "message": str(result.message),
        "optimize_scale": optimize_scale,
        "tolerance": 1e-08,
        "ftol": 1e-08,
        "xtol": 1e-08,
        "gtol": 1e-06,
        "max_nfev": max_nfev,
        "status": int(result.status),
        "cost": float(result.cost),
    }
    if diagnostic_path:
        Path(diagnostic_path).write_text(
            json.dumps(diagnostics, indent=2, allow_nan=False) + "\n"
        )
    if not result.success or not np.isfinite(output).all():
        raise RuntimeError(
            f"Sim3 graph failed: {result.message}; nfev={result.nfev}, optimality={result.optimality:.3g}"
        )
    return (output, diagnostics)


def close_window_sim3_loop(
    model, images, result, *, config=None, save_dir=None, device=None, amp=False, progress=None
):
    cfg = WindowLoopSim3Config(**dict(config or {}))
    if (
        min(
            cfg.keyframe_stride,
            cfg.min_frame_separation,
            cfg.retrieval_top_k,
            cfg.max_candidates,
            cfg.max_reinfer_candidates,
            cfg.loop_chunk_size,
            cfg.max_graph_evaluations,
        )
        < 1
    ):
        raise ValueError(
            "Loop sampling, separation and candidate limits must be positive"
        )
    if (
        not 0 <= cfg.retrieval_score_threshold <= 1
        or not 0 < cfg.min_geometry_inlier_ratio <= 1
    ):
        raise ValueError("Invalid retrieval score or geometry inlier threshold")
    device = torch.device(device or next(model.parameters()).device)
    folder = Path(save_dir) if save_dir else None
    if folder:
        folder.mkdir(parents=True, exist_ok=True)
    images = images.detach().cpu()
    chunks = result.chunks
    initial = [t.to(dtype=torch.float64, device="cpu") for t in result.chunk_sim3]
    owners = result.geometry.chunk_id.detach().cpu().numpy()
    if len(images) != result.num_frames or len(chunks) != len(initial):
        raise ValueError("Window result and loop inputs differ")
    started = time.perf_counter()
    if progress:
        progress("Searching for loops")
    candidates, nkeys = retrieve(
        owners, cfg, getattr(result, "frame_cls", None)
    )
    retrieval_seconds = time.perf_counter() - started
    alignment_cfg = WindowAlignConfig(device="cpu", verbose=False)
    graph_edges = [
        {
            "source": i,
            "destination": i + 1,
            "kind": "overlap",
            "measurement": (initial[i + 1].inverse() @ initial[i])
            .to_matrix()
            .numpy()
            .tolist(),
        }
        for i in range(len(chunks) - 1)
    ]
    records = []
    reinfer_seconds = 0.0
    feature_seconds = 0.0
    attempted = 0
    accepted = 0
    for index, candidate in enumerate(candidates):
        if progress:
            progress(f"Checking loop {index+1} / {len(candidates)}")
        source, destination = (candidate["src"], candidate["dst"])
        wi, wj = (int(owners[source]), int(owners[destination]))
        record = {**candidate, "source_window": wi, "destination_window": wj}
        feature_started = time.perf_counter()
        pa, pb = feature_matches(images, source, destination)
        feature_seconds += time.perf_counter() - feature_started
        if len(pa) < cfg.min_feature_inliers:
            records.append(
                {
                    **record,
                    "accepted": False,
                    "reason": "insufficient_feature_inliers",
                    "feature_inliers": len(pa),
                }
            )
            continue
        ids = []
        for frame, window in ((source, wi), (destination, wj)):
            native = chunks[window].spec.indices
            pos = native.index(frame)
            start = max(
                0,
                min(
                    pos - cfg.loop_chunk_size // 2,
                    len(native) - cfg.loop_chunk_size,
                ),
            )
            ids.extend(native[start : start + cfg.loop_chunk_size])
        ids = sorted(set(ids))
        infer_started = time.perf_counter()
        spec = ChunkSpec(index=len(chunks), indices=ids, shared_prev=[])
        with torch.no_grad():
            bridge = run_chunked_inference(
                model, images, [spec], device=device, amp=amp, store_device="cpu"
            )[0]
        reinfer_seconds += time.perf_counter() - infer_started
        attempted += 1
        valid, geometry_stats = bridge_geometry(
            bridge, source, destination, pa, pb, cfg
        )
        record.update(geometry_stats)
        if not valid:
            records.append(
                {
                    **record,
                    "accepted": False,
                    "reason": "joint_reinference_geometry",
                }
            )
        else:
            ai, sa = estimate_pairwise_window_sim3(
                chunks[wi], bridge, alignment_cfg
            )
            aj, sb = estimate_pairwise_window_sim3(
                chunks[wj], bridge, alignment_cfg
            )
            if sa["scale_fallback"] or sb["scale_fallback"]:
                records.append(
                    {
                        **record,
                        "accepted": False,
                        "reason": "insufficient_shared_depth",
                    }
                )
            else:
                measurement = aj @ ai.inverse()
                graph_edges.append(
                    {
                        "source": wi,
                        "destination": wj,
                        "kind": "loop",
                        "measurement": measurement.to_matrix().numpy().tolist(),
                        "quality": float(geometry_stats["geometry_inlier_ratio"]),
                    }
                )
                accepted += 1
                records.append(
                    {
                        **record,
                        "accepted": True,
                        "bridge_frame_ids": ids,
                        "source_alignment": sa,
                        "destination_alignment": sb,
                    }
                )
        print("[vo-sim3]", records[-1], flush=True)
        del bridge
        if attempted >= cfg.max_reinfer_candidates:
            break
    if progress:
        progress("Finalizing camera trajectory")
    pgo_started = time.perf_counter()
    baseline_scales = result.depth_scale.detach().cpu().clone()
    solver = {"skipped": "no verified loop edges"}
    initial_matrices = np.stack([t.to_matrix().numpy() for t in initial])
    if accepted:
        if folder:
            (folder / "graph_edges.json").write_text(
                json.dumps(graph_edges, indent=2, allow_nan=False) + "\n"
            )
            np.savez_compressed(
                folder / "initial_transforms.npz", initial=initial_matrices
            )
        optimized, solver = solve_window_graph(
            initial_matrices,
            graph_edges,
            loop_weight=cfg.loop_weight,
            max_nfev=cfg.max_graph_evaluations,
            diagnostic_path=folder / "graph_solver.json" if folder else None,
        )
        transforms = []
        for matrix in optimized:
            scale = float(np.cbrt(np.linalg.det(matrix[:3, :3])))
            transforms.append(
                Sim3(
                    torch.tensor(scale),
                    torch.tensor(matrix[:3, :3] / scale),
                    torch.tensor(matrix[:3, 3]),
                ).to(dtype=torch.float32)
            )
        result.geometry = _stitch_later_window_owned(
            chunks, transforms, num_frames=len(images), device=torch.device("cpu")
        )
        result.chunk_sim3 = transforms
        result.depth_scale = torch.tensor([float(t.scale) for t in transforms])[
            result.geometry.chunk_id
        ]
    pgo_seconds = time.perf_counter() - pgo_started
    info = {
        "backend": "DINOv3 CLS + verified native-window Sim3 graph",
        "config": asdict(cfg),
        "feature_estimation_guard": True,
        "implementation_revision": "v4",
        "graph_gradient_tolerance": 1e-06,
        "num_frames": len(images),
        "num_windows": len(chunks),
        "num_keyframes": nkeys,
        "num_candidates": len(candidates),
        "num_reinfer_candidates": attempted,
        "num_loop_edges": accepted,
        "retrieval_seconds": retrieval_seconds,
        "feature_seconds": feature_seconds,
        "reinfer_seconds": reinfer_seconds,
        "pgo_and_restitch_seconds": pgo_seconds,
        "total_seconds": time.perf_counter() - started,
        "solver": solver,
        "geometry": "native window depth and camera centers receive the SAME optimized Sim3 scale",
        "window_scale_corrections": [
            float(result.chunk_sim3[i].scale / initial[i].scale)
            for i in range(len(chunks))
        ],
    }
    result.stats.update(
        assembly_mode="vo_sim3",
        num_windows=len(chunks),
        global_sim3_optimization=bool(accepted),
        loop_closure=info,
    )
    if folder:
        for name, data in [
            ("loop_info.json", info),
            ("retrieval_candidates.json", candidates),
            ("loop_verification.json", records),
            ("graph_edges.json", graph_edges),
        ]:
            (folder / name).write_text(
                json.dumps(data, indent=2, allow_nan=False) + "\n"
            )
        np.savez_compressed(
            folder / "transforms.npz",
            initial=np.stack([t.to_matrix().numpy() for t in initial]),
            optimized=np.stack(
                [t.to_matrix().detach().cpu().numpy() for t in result.chunk_sim3]
            ),
            frame_depth_scale_correction=(
                result.depth_scale.cpu() / baseline_scales
            ).numpy(),
        )
    return (result, info)
