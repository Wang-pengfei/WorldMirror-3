"""Isolated Open3D worker for one SpatialBench scene."""

from __future__ import annotations
import os
import pickle
import sys
import numpy as np


def _load_gt_pointcloud(path, num_points=1000000, seed=None):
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
            pts = pts[rng.choice(pts.shape[0], num_points, replace=False)]
    return np.ascontiguousarray(pts, dtype=np.float32)


def main(manifest_path):
    os.environ["BENCHMARK_PC_WORKERS"] = os.environ.get(
        "SB_PC_WORKERS", os.environ.get("BENCHMARK_PC_WORKERS", "1")
    )
    os.environ["OMP_NUM_THREADS"] = os.environ.get(
        "SB_PC_OMP_NUM_THREADS", os.environ.get("OMP_NUM_THREADS", "1")
    )
    os.environ["OPENBLAS_NUM_THREADS"] = os.environ.get(
        "SB_PC_OPENBLAS_NUM_THREADS", os.environ.get("OPENBLAS_NUM_THREADS", "1")
    )
    os.environ["MKL_NUM_THREADS"] = os.environ.get(
        "SB_PC_MKL_NUM_THREADS", os.environ.get("MKL_NUM_THREADS", "1")
    )
    os.environ["NUMEXPR_NUM_THREADS"] = os.environ.get(
        "SB_PC_NUMEXPR_NUM_THREADS", os.environ.get("NUMEXPR_NUM_THREADS", "1")
    )
    from .spatialbench_metrics import (
        compute_pointcloud_metrics,
        fuse_depth_to_pointcloud,
    )

    with open(manifest_path, "rb") as handle:
        manifest = pickle.load(handle)
    arrays = {
        name: np.load(path, mmap_mode="r", allow_pickle=False)
        for name, path in manifest["array_paths"].items()
    }
    random_seed = manifest.get("random_seed")
    random_seed = None if random_seed is None else int(random_seed)
    gt_pc = _load_gt_pointcloud(manifest["gt_mesh_path"], seed=random_seed)
    max_depth = manifest.get("max_depth")
    print(
        f"[pointcloud:worker] scene={manifest['scene_id']} attempt={manifest.get('attempt_name', 'official')} gt_pc={len(gt_pc)} max_depth={('official' if max_depth is None else f'{max_depth:.6g}')}",
        flush=True,
    )
    result = {}
    if len(gt_pc) > 0:
        common = dict(
            depths=arrays["pred_depth"],
            images_raw=arrays["images_raw"],
            source_dataset=manifest["source_dataset"],
        )
        if max_depth is not None:
            common["max_depth"] = max_depth
        pc_gt_pose = fuse_depth_to_pointcloud(
            extrinsics=arrays["gt_poses"], intrinsics=arrays["gt_intrinsic"], **common
        )
        if len(pc_gt_pose) > 0:
            result["pointcloud_gt_pose"] = compute_pointcloud_metrics(
                pc_gt_pose, gt_pc, **manifest["pc_params"]
            )
        if "aligned_poses" in arrays:
            pc_pred_pose = fuse_depth_to_pointcloud(
                extrinsics=arrays["aligned_poses"],
                intrinsics=arrays["pred_intrinsic"],
                **common,
            )
            if len(pc_pred_pose) > 0:
                result["pointcloud_pred_pose"] = compute_pointcloud_metrics(
                    pc_pred_pose, gt_pc, **manifest["pc_params"]
                )
    with open(manifest["result_path"], "wb") as handle:
        pickle.dump(result, handle, protocol=pickle.HIGHEST_PROTOCOL)
    print(
        f"[pointcloud:worker] DONE scene={manifest['scene_id']} keys={sorted(result)}",
        flush=True,
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m ...pointcloud_worker MANIFEST.pkl")
    main(sys.argv[1])
