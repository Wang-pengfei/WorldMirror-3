#!/usr/bin/env python3
"""Build scalable metric-scale co-visibility sidecars for Taskonomy H5.

The raw Taskonomy H5s contain many camera rotations at exactly the same
physical camera center (median ~= 125 and mean ~= 145 views/position in the
current corpus).  Running an all-view O(N^2) overlap build is both wasteful and
biased toward those rotational sweeps.  This builder therefore:

1. clusters frames by metric camera center;
2. keeps at most ``max_views_per_position`` angularly diverse representatives;
3. forms exact-test candidates from BOTH:
   * camera positions within a metric indoor radius; and
   * a global sparse world-voxel index built from the depth maps, which can
     recover long-range line-of-sight candidates outside that radius;
4. evaluates candidate pairs with bidirectional, depth-consistent
   reprojection; and
5. stores a compact symmetric CSR graph as a read-only sidecar NPZ.

The source H5 is never modified.  Writes are atomic, existing valid outputs are
skipped, and building/shard/worker controls make a future full-corpus run
resumable.  Run a representative pilot and inspect its exported PLY before
starting all buildings.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import math
import os
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path

for _name in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_name, "1")

import cv2
import h5py
import hdf5plugin  # noqa: F401
import numpy as np
from scipy.spatial import cKDTree


from .covisibility import _backproject
from .surface_covisibility import (
    depth_to_camera_normals,
    rgb_texture_std,
    sample_world_surfaces,
    surface_covis_directed,
)


FORMAT_VERSION = "taskonomy_covis_rgb_surface_v4"


@dataclass(frozen=True)
class BuildConfig:
    position_tolerance_m: float = 1e-4
    max_views_per_position: int = 16
    graph_resolution: int = 128
    exact_stride: int = 4
    exact_max_points: int = 2048
    coarse_stride: int = 8
    voxel_size_m: float = 0.75
    max_voxel_views: int = 96
    min_shared_voxels: int = 2
    radius_m: float = 10.0
    candidates_per_position: int = 4
    max_local_candidates: int = 192
    max_global_candidates: int = 64
    global_candidates_per_position: int = 2
    normal_depth_jump_abs_m: float = 0.05
    normal_depth_jump_rel: float = 0.03
    point_tolerance_m: float = 0.05
    plane_tolerance_m: float = 0.03
    normal_cosine_min: float = 0.75
    min_directed_score: float = 0.05
    color_l1_threshold: float = 40.0
    texture_std_min: float = 4.0
    min_photometric_ratio: float = 0.50
    min_appearance_score: float = 0.005
    min_score: float = 0.05
    top_k: int = 96

    def validate(self):
        if self.position_tolerance_m <= 0:
            raise ValueError("position_tolerance_m must be > 0")
        if self.max_views_per_position <= 0:
            raise ValueError("max_views_per_position must be > 0")
        if self.graph_resolution < 16:
            raise ValueError("graph_resolution must be >= 16")
        if self.exact_stride <= 0 or self.coarse_stride <= 0:
            raise ValueError("strides must be > 0")
        if self.exact_max_points <= 0:
            raise ValueError("exact_max_points must be > 0")
        if self.voxel_size_m <= 0 or self.radius_m <= 0:
            raise ValueError("voxel_size_m and radius_m must be > 0")
        if self.max_voxel_views <= 1:
            raise ValueError("max_voxel_views must be > 1")
        if self.min_shared_voxels <= 0:
            raise ValueError("min_shared_voxels must be > 0")
        if self.candidates_per_position <= 0:
            raise ValueError("candidates_per_position must be > 0")
        if self.max_local_candidates <= 0:
            raise ValueError("max_local_candidates must be > 0")
        if self.max_global_candidates < 0:
            raise ValueError("max_global_candidates must be >= 0")
        if self.global_candidates_per_position <= 0:
            raise ValueError("global_candidates_per_position must be > 0")
        if self.normal_depth_jump_abs_m <= 0:
            raise ValueError("normal_depth_jump_abs_m must be > 0")
        if not (0 < self.normal_depth_jump_rel < 1):
            raise ValueError("normal_depth_jump_rel must be in (0, 1)")
        if self.plane_tolerance_m <= 0:
            raise ValueError("plane_tolerance_m must be > 0")
        if self.point_tolerance_m <= 0:
            raise ValueError("point_tolerance_m must be > 0")
        if not (-1 <= self.normal_cosine_min <= 1):
            raise ValueError("normal_cosine_min must be in [-1, 1]")
        if not (0 <= self.min_directed_score <= 1):
            raise ValueError("min_directed_score must be in [0, 1]")
        if self.color_l1_threshold <= 0:
            raise ValueError("color_l1_threshold must be > 0")
        if self.texture_std_min < 0:
            raise ValueError("texture_std_min must be >= 0")
        if not (0 <= self.min_photometric_ratio <= 1):
            raise ValueError("min_photometric_ratio must be in [0, 1]")
        if not (0 <= self.min_appearance_score <= 1):
            raise ValueError("min_appearance_score must be in [0, 1]")
        if not (0 <= self.min_score <= 1):
            raise ValueError("min_score must be in [0, 1]")
        if self.top_k <= 0:
            raise ValueError("top_k must be > 0")


def _decode_strings(values):
    return [
        x.decode("utf-8") if isinstance(x, bytes) else str(x)
        for x in values
    ]


def _stable_position_groups(centers, tolerance_m):
    """Return stable first-seen physical-position groups."""
    quantized = np.round(
        np.asarray(centers, dtype=np.float64) / float(tolerance_m)
    ).astype(np.int64)
    key_to_position = {}
    groups = []
    inverse = np.empty(len(quantized), dtype=np.int32)
    for frame_id, key_arr in enumerate(quantized):
        key = tuple(int(x) for x in key_arr)
        position_id = key_to_position.get(key)
        if position_id is None:
            position_id = len(groups)
            key_to_position[key] = position_id
            groups.append([])
        groups[position_id].append(frame_id)
        inverse[frame_id] = position_id
    groups = [np.asarray(x, dtype=np.int32) for x in groups]
    return groups, inverse


def _angular_fps(frame_ids, optical_axes, limit):
    """Deterministic farthest-point sampling on unit optical-axis directions."""
    frame_ids = np.asarray(frame_ids, dtype=np.int32)
    if len(frame_ids) <= limit:
        return frame_ids.copy()

    axes = np.asarray(optical_axes[frame_ids], dtype=np.float64)
    norms = np.linalg.norm(axes, axis=1, keepdims=True)
    axes = axes / np.clip(norms, 1e-12, None)

    # Start from the lowest source frame id, then repeatedly choose the
    # direction with the largest minimum angular chord distance.
    chosen_local = [0]
    min_distance = 1.0 - np.clip(axes @ axes[0], -1.0, 1.0)
    min_distance[0] = -np.inf
    while len(chosen_local) < limit:
        best_value = float(np.max(min_distance))
        ties = np.flatnonzero(
            np.isclose(min_distance, best_value, rtol=0.0, atol=1e-12)
        )
        pick = int(ties[np.argmin(frame_ids[ties])])
        chosen_local.append(pick)
        distance = 1.0 - np.clip(axes @ axes[pick], -1.0, 1.0)
        min_distance = np.minimum(min_distance, distance)
        min_distance[np.asarray(chosen_local, dtype=np.int64)] = -np.inf
    return frame_ids[np.asarray(chosen_local, dtype=np.int64)]


def _select_representatives(poses, config):
    centers = np.asarray(poses[:, :3, 3], dtype=np.float64)
    axes = np.asarray(poses[:, :3, 2], dtype=np.float64)
    groups, full_position_ids = _stable_position_groups(
        centers, config.position_tolerance_m
    )

    representative_ids = []
    node_position_ids = []
    position_centers = []
    source_counts = []
    for position_id, frame_ids in enumerate(groups):
        selected = _angular_fps(
            frame_ids, axes, config.max_views_per_position
        )
        representative_ids.extend(int(x) for x in selected)
        node_position_ids.extend([position_id] * len(selected))
        position_centers.append(centers[frame_ids].mean(axis=0))
        source_counts.append(len(frame_ids))

    return (
        np.asarray(representative_ids, dtype=np.int32),
        np.asarray(node_position_ids, dtype=np.int32),
        np.asarray(position_centers, dtype=np.float32),
        np.asarray(source_counts, dtype=np.int32),
        full_position_ids,
    )


def _resize_depth_and_intrinsics(depth, intrinsic, resolution):
    height, width = depth.shape
    if height == resolution and width == resolution:
        return depth.astype(np.float32, copy=False), intrinsic.astype(
            np.float64, copy=True
        )
    resized = cv2.resize(
        depth.astype(np.float32),
        (resolution, resolution),
        interpolation=cv2.INTER_NEAREST,
    )
    scale_x = resolution / float(width)
    scale_y = resolution / float(height)
    intrinsic = intrinsic.astype(np.float64, copy=True)
    intrinsic[0, :] *= scale_x
    intrinsic[1, :] *= scale_y
    return resized, intrinsic


def _read_representative_geometry(h5_file, source_ids, resolution):
    """Read representatives in source-index order, then restore node order."""
    order = np.argsort(source_ids)
    sorted_ids = source_ids[order]
    depths_sorted = []
    intrinsics_sorted = []
    rgbs_sorted = []
    for done, source_id in enumerate(sorted_ids):
        depth = h5_file["depth_clean"][int(source_id)]
        intrinsic = h5_file["intrinsics"][int(source_id)]
        depth, intrinsic = _resize_depth_and_intrinsics(
            depth, intrinsic, resolution
        )
        depths_sorted.append(depth)
        intrinsics_sorted.append(intrinsic)
        jpeg = np.asarray(h5_file["rgb"][int(source_id)])
        bgr = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"cannot decode rgb row {int(source_id)}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[:2] != (resolution, resolution):
            rgb = cv2.resize(
                rgb,
                (resolution, resolution),
                interpolation=cv2.INTER_AREA,
            )
        rgbs_sorted.append(rgb)
        if (done + 1) % 1000 == 0:
            print(
                f"  [read] representative depth {done + 1}/{len(sorted_ids)}",
                flush=True,
            )

    inverse_order = np.empty_like(order)
    inverse_order[order] = np.arange(len(order))
    depths = np.stack(depths_sorted, axis=0)[inverse_order]
    intrinsics = np.stack(intrinsics_sorted, axis=0)[inverse_order]
    rgbs = np.stack(rgbs_sorted, axis=0)[inverse_order]
    poses = _read_indexed_1d(h5_file["poses"], source_ids).astype(np.float64)
    return depths, intrinsics, poses, rgbs


def _read_indexed_1d(dataset, source_ids):
    """Read arbitrary-order rows from an HDF5 1-D dataset."""
    source_ids = np.asarray(source_ids, dtype=np.int64)
    order = np.argsort(source_ids)
    sorted_values = dataset[source_ids[order]]
    inverse_order = np.empty_like(order)
    inverse_order[order] = np.arange(len(order))
    return sorted_values[inverse_order]


def _world_points(depths, intrinsics, poses, stride, max_points):
    rng = np.random.default_rng(0)
    output = []
    for node_id, (depth, intrinsic, pose) in enumerate(
        zip(depths, intrinsics, poses)
    ):
        points_camera, _ = _backproject(depth, intrinsic, stride)
        if len(points_camera) > max_points:
            keep = rng.choice(
                len(points_camera), size=max_points, replace=False
            )
            points_camera = points_camera[keep]
        if len(points_camera):
            points_world = (
                points_camera @ pose[:3, :3].T + pose[:3, 3][None]
            )
        else:
            points_world = points_camera
        output.append(points_world.astype(np.float32))
        if (node_id + 1) % 1000 == 0:
            print(
                f"  [geometry] backprojected {node_id + 1}/{len(depths)}",
                flush=True,
            )
    return output


def _world_surfaces(depths, intrinsics, poses, config):
    """Precompute exact source surface samples and target normal maps."""
    rng = np.random.default_rng(0)
    world_points = []
    world_normals = []
    source_pixels = []
    camera_normals = []
    for node_id, (depth, intrinsic, pose) in enumerate(
        zip(depths, intrinsics, poses)
    ):
        target_normals = depth_to_camera_normals(
            depth,
            intrinsic,
            depth_jump_abs_m=config.normal_depth_jump_abs_m,
            depth_jump_rel=config.normal_depth_jump_rel,
        )
        points, normals, pixels = sample_world_surfaces(
            depth,
            intrinsic,
            pose,
            stride=config.exact_stride,
            max_points=config.exact_max_points,
            depth_jump_abs_m=config.normal_depth_jump_abs_m,
            depth_jump_rel=config.normal_depth_jump_rel,
            rng=rng,
            return_pixels=True,
        )
        world_points.append(points)
        world_normals.append(normals)
        source_pixels.append(pixels)
        camera_normals.append(target_normals)
        if (node_id + 1) % 1000 == 0:
            print(
                f"  [surface] prepared {node_id + 1}/{len(depths)}",
                flush=True,
            )
    return world_points, world_normals, source_pixels, camera_normals


def _build_voxel_index(world_points, voxel_size_m, max_voxel_views):
    """Build sparse visible-surface postings and per-node unique voxels."""
    node_voxels = []
    postings = collections.defaultdict(list)
    for node_id, points_world in enumerate(world_points):
        if len(points_world) == 0:
            voxels = np.empty((0, 3), dtype=np.int32)
        else:
            voxels = np.unique(
                np.floor(
                    np.asarray(points_world, dtype=np.float64) / voxel_size_m
                ).astype(np.int32),
                axis=0,
            )
        keys = [tuple(int(x) for x in row) for row in voxels]
        node_voxels.append(keys)
        for key in keys:
            postings[key].append(node_id)

    # Over-populated voxels are typically large floor/wall patches.  Skipping
    # them prevents ubiquitous surfaces from creating quadratic global lists.
    useful = {
        key: np.asarray(value, dtype=np.int32)
        for key, value in postings.items()
        if 1 < len(value) <= max_voxel_views
    }
    return node_voxels, useful, len(postings)


def _shared_voxel_counts(node_id, node_voxels, postings):
    counts = collections.Counter()
    for key in node_voxels[node_id]:
        for other in postings.get(key, ()):
            other = int(other)
            if other != node_id:
                counts[other] += 1
    return counts


def _nodes_by_position(node_position_ids, n_positions):
    groups = [[] for _ in range(n_positions)]
    for node_id, position_id in enumerate(node_position_ids):
        groups[int(position_id)].append(node_id)
    return [np.asarray(x, dtype=np.int32) for x in groups]


def _rank_position_candidates(
    source_node,
    candidate_nodes,
    shared_counts,
    centers,
    axes,
):
    source_center = centers[source_node]
    source_axis = axes[source_node]

    def rank(node_id):
        shared = int(shared_counts.get(int(node_id), 0))
        direction_similarity = float(
            np.clip(np.dot(source_axis, axes[int(node_id)]), -1.0, 1.0)
        )
        distance = float(
            np.linalg.norm(centers[int(node_id)] - source_center)
        )
        return (-shared, -direction_similarity, distance, int(node_id))

    return sorted((int(x) for x in candidate_nodes), key=rank)


def _build_candidate_pairs(
    centers,
    axes,
    position_centers,
    node_position_ids,
    node_voxels,
    postings,
    config,
):
    n_nodes = len(centers)
    n_positions = len(position_centers)
    by_position = _nodes_by_position(node_position_ids, n_positions)
    position_tree = cKDTree(position_centers)
    radius_positions = position_tree.query_ball_point(
        position_centers, r=config.radius_m
    )

    pairs = set()
    candidate_count = np.zeros(n_nodes, dtype=np.int32)
    local_count = np.zeros(n_nodes, dtype=np.int32)
    global_count = np.zeros(n_nodes, dtype=np.int32)
    shared_nonzero = np.zeros(n_nodes, dtype=np.int32)

    for source_node in range(n_nodes):
        source_position = int(node_position_ids[source_node])
        shared_counts = _shared_voxel_counts(
            source_node, node_voxels, postings
        )
        shared_nonzero[source_node] = sum(
            count >= config.min_shared_voxels
            for count in shared_counts.values()
        )

        local = []
        for position_id in radius_positions[source_position]:
            ranked = _rank_position_candidates(
                source_node,
                by_position[int(position_id)],
                shared_counts,
                centers,
                axes,
            )
            for node_id in ranked[: config.candidates_per_position]:
                if node_id != source_node:
                    local.append(node_id)

        # Keep candidates with observed shared world voxels first, then the
        # nearest/orientation-ranked metric fallbacks.
        local = sorted(
            set(local),
            key=lambda node_id: (
                -int(shared_counts.get(node_id, 0)),
                float(np.linalg.norm(centers[node_id] - centers[source_node])),
                -float(np.dot(axes[source_node], axes[node_id])),
                node_id,
            ),
        )[: config.max_local_candidates]
        selected = set(local)
        local_count[source_node] = len(local)

        if config.max_global_candidates:
            local_positions = set(
                int(x) for x in radius_positions[source_position]
            )
            ranked_global = sorted(
                (
                    (int(node_id), int(count))
                    for node_id, count in shared_counts.items()
                    if count >= config.min_shared_voxels
                    and int(node_position_ids[int(node_id)])
                    not in local_positions
                ),
                key=lambda item: (
                    -item[1],
                    -float(
                        np.dot(axes[source_node], axes[int(item[0])])
                    ),
                    float(
                        np.linalg.norm(
                            centers[int(item[0])] - centers[source_node]
                        )
                    ),
                    int(item[0]),
                ),
            )
            per_position = collections.Counter()
            for node_id, _count in ranked_global:
                position_id = int(node_position_ids[node_id])
                if (
                    per_position[position_id]
                    >= config.global_candidates_per_position
                ):
                    continue
                if node_id in selected or node_id == source_node:
                    continue
                selected.add(node_id)
                per_position[position_id] += 1
                global_count[source_node] += 1
                if global_count[source_node] >= config.max_global_candidates:
                    break

        candidate_count[source_node] = len(selected)
        for target_node in selected:
            if target_node == source_node:
                continue
            pair = (
                (source_node, target_node)
                if source_node < target_node
                else (target_node, source_node)
            )
            pairs.add(pair)

        if (source_node + 1) % 500 == 0:
            print(
                f"  [candidate] {source_node + 1}/{n_nodes}; "
                f"unique_pairs={len(pairs):,}",
                flush=True,
            )

    stats = {
        "candidate_directed_count": int(candidate_count.sum()),
        "candidate_unique_pair_count": int(len(pairs)),
        "candidate_degree_min": int(candidate_count.min()),
        "candidate_degree_median": float(np.median(candidate_count)),
        "candidate_degree_mean": float(candidate_count.mean()),
        "candidate_degree_p90": float(np.percentile(candidate_count, 90)),
        "candidate_degree_max": int(candidate_count.max(initial=0)),
        "local_candidate_mean": float(local_count.mean()),
        "global_candidate_mean": float(global_count.mean()),
        "shared_voxel_candidate_mean": float(shared_nonzero.mean()),
    }
    return np.asarray(sorted(pairs), dtype=np.int32), stats


def _compute_exact_edges(
    pairs,
    world_points,
    world_normals,
    source_pixels,
    depths,
    camera_normals,
    rgbs,
    textures,
    intrinsics,
    poses,
    config,
):
    edges = []
    started = time.perf_counter()
    for pair_index, (source, target) in enumerate(pairs):
        source = int(source)
        target = int(target)
        details_st = surface_covis_directed(
            world_points[source],
            world_normals[source],
            intrinsics[target],
            poses[target],
            depths[target],
            camera_normals[target],
            point_tolerance_m=config.point_tolerance_m,
            plane_tolerance_m=config.plane_tolerance_m,
            normal_cosine_min=config.normal_cosine_min,
            source_pixels_yx=source_pixels[source],
            source_rgb=rgbs[source],
            source_texture=textures[source],
            target_rgb=rgbs[target],
            target_texture=textures[target],
            color_l1_threshold=config.color_l1_threshold,
            texture_std_min=config.texture_std_min,
            return_details=True,
        )
        details_ts = surface_covis_directed(
            world_points[target],
            world_normals[target],
            intrinsics[source],
            poses[source],
            depths[source],
            camera_normals[source],
            point_tolerance_m=config.point_tolerance_m,
            plane_tolerance_m=config.plane_tolerance_m,
            normal_cosine_min=config.normal_cosine_min,
            source_pixels_yx=source_pixels[target],
            source_rgb=rgbs[target],
            source_texture=textures[target],
            target_rgb=rgbs[source],
            target_texture=textures[source],
            color_l1_threshold=config.color_l1_threshold,
            texture_std_min=config.texture_std_min,
            return_details=True,
        )
        score_st = details_st["geometric_score"]
        score_ts = details_ts["geometric_score"]
        # Geometric mean penalizes highly asymmetric relations much more than
        # the old arithmetic mean, while retaining useful crop-vs-wide-view
        # pairs. The explicit directional floor prevents one nearly-zero
        # direction from being hidden by the other.
        score = math.sqrt(score_st * score_ts)
        if (
            score >= config.min_score
            and min(score_st, score_ts) >= config.min_directed_score
            and min(
                details_st["photometric_inlier_ratio"],
                details_ts["photometric_inlier_ratio"],
            ) >= config.min_photometric_ratio
            and min(
                details_st["appearance_score"],
                details_ts["appearance_score"],
            ) >= config.min_appearance_score
        ):
            edges.append(
                (
                    source,
                    target,
                    score,
                    score_st,
                    score_ts,
                    details_st["photometric_inlier_ratio"],
                    details_ts["photometric_inlier_ratio"],
                    details_st["appearance_score"],
                    details_ts["appearance_score"],
                )
            )

        done = pair_index + 1
        if done % 10000 == 0 or done == len(pairs):
            elapsed = time.perf_counter() - started
            rate = done / max(elapsed, 1e-9)
            eta = (len(pairs) - done) / max(rate, 1e-9)
            print(
                f"  [exact] {done:,}/{len(pairs):,} pairs, "
                f"kept={len(edges):,}, {rate:.0f} pair/s, "
                f"eta={eta / 60:.1f} min",
                flush=True,
            )
    return np.asarray(edges, dtype=np.float32).reshape(-1, 9)


def _symmetric_topk_csr(undirected_edges, n_nodes, top_k):
    """Top-K per endpoint, union selections, then emit symmetric CSR."""
    incident = [[] for _ in range(n_nodes)]
    for edge_id, edge in enumerate(undirected_edges):
        source, target, score = edge[:3]
        source, target = int(source), int(target)
        score = float(score)
        incident[source].append((score, target, edge_id))
        incident[target].append((score, source, edge_id))

    keep_edge_ids = set()
    for neighbours in incident:
        neighbours.sort(key=lambda item: (-item[0], item[1]))
        keep_edge_ids.update(
            edge_id for _score, _other, edge_id in neighbours[:top_k]
        )

    adjacency = [[] for _ in range(n_nodes)]
    kept_undirected = []
    for edge_id in sorted(keep_edge_ids):
        edge = undirected_edges[edge_id]
        source, target, score = edge[:3]
        source, target, score = int(source), int(target), float(score)
        adjacency[source].append((target, score))
        adjacency[target].append((source, score))
        kept_undirected.append(edge)

    indptr = [0]
    indices = []
    scores = []
    for neighbours in adjacency:
        neighbours.sort(key=lambda item: (-item[1], item[0]))
        indices.extend(other for other, _score in neighbours)
        scores.extend(score for _other, score in neighbours)
        indptr.append(len(indices))

    return (
        np.asarray(indptr, dtype=np.int64),
        np.asarray(indices, dtype=np.int32),
        np.asarray(scores, dtype=np.float32),
        np.asarray(kept_undirected, dtype=np.float32).reshape(-1, 9),
    )


def _config_json(config):
    return json.dumps(asdict(config), sort_keys=True, separators=(",", ":"))


def _config_hash(config):
    return hashlib.sha1(_config_json(config).encode("utf-8")).hexdigest()[:12]


def _validate_existing(path, building, config):
    try:
        with np.load(path, allow_pickle=False) as data:
            return (
                str(data["format_version"]) == FORMAT_VERSION
                and str(data["building"]) == building
                and str(data["config_json"]) == _config_json(config)
                and len(data["indptr"]) == int(data["n_nodes"]) + 1
            )
    except Exception:
        return False


def _atomic_savez(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        with open(tmp_path, "wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def build_one(root, out_dir, building, config, overwrite=False):
    config.validate()
    source_path = Path(root) / f"{building}.h5"
    output_path = Path(out_dir) / f"{building}.npz"
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    if output_path.exists() and not overwrite:
        if _validate_existing(output_path, building, config):
            return {
                "building": building,
                "status": "skip",
                "path": str(output_path),
            }
        raise RuntimeError(
            f"{output_path} exists but its format/config differs; "
            "use --overwrite or a different --out-dir"
        )

    started = time.perf_counter()
    print(
        f"[build] {building}: source={source_path}, "
        f"config={_config_hash(config)}",
        flush=True,
    )
    with h5py.File(source_path, "r", locking=False) as h5_file:
        if not bool(h5_file.attrs.get("is_metric", False)):
            raise ValueError(f"{source_path}: is_metric is not true")
        depth_unit = str(h5_file.attrs.get("depth_unit", ""))
        if depth_unit != "meter":
            raise ValueError(
                f"{source_path}: expected depth_unit=meter, got {depth_unit!r}"
            )
        poses_full = h5_file["poses"][:].astype(np.float64)
        source_ids, node_position_ids, position_centers, position_counts, _ = (
            _select_representatives(poses_full, config)
        )
        frame_point_ids = np.asarray(
            _decode_strings(_read_indexed_1d(h5_file["point_ids"], source_ids))
        )
        frame_view_ids = np.asarray(
            _decode_strings(_read_indexed_1d(h5_file["view_ids"], source_ids))
        )
        depths, intrinsics, poses, rgbs = _read_representative_geometry(
            h5_file, source_ids, config.graph_resolution
        )

    n_frames = len(poses_full)
    del poses_full
    n_nodes = len(source_ids)
    centers = poses[:, :3, 3].astype(np.float64)
    axes = poses[:, :3, 2].astype(np.float64)
    axes /= np.clip(np.linalg.norm(axes, axis=1, keepdims=True), 1e-12, None)
    print(
        f"  [representatives] frames={n_frames:,}, "
        f"positions={len(position_centers):,}, nodes={n_nodes:,}, "
        f"views/position source median={np.median(position_counts):.0f} "
        f"max={position_counts.max(initial=0)}, "
        f"kept max={config.max_views_per_position}",
        flush=True,
    )

    world_points, world_normals, source_pixels, camera_normals = _world_surfaces(
        depths, intrinsics, poses, config
    )
    textures = np.stack([rgb_texture_std(rgb) for rgb in rgbs], axis=0)
    coarse_world_points = _world_points(
        depths,
        intrinsics,
        poses,
        stride=config.coarse_stride,
        max_points=config.exact_max_points,
    )
    node_voxels, postings, total_voxels = _build_voxel_index(
        coarse_world_points,
        config.voxel_size_m,
        config.max_voxel_views,
    )
    del coarse_world_points
    print(
        f"  [voxel] total={total_voxels:,}, "
        f"useful={len(postings):,}, size={config.voxel_size_m:g}m",
        flush=True,
    )

    pairs, candidate_stats = _build_candidate_pairs(
        centers,
        axes,
        position_centers,
        node_position_ids,
        node_voxels,
        postings,
        config,
    )
    del node_voxels, postings
    undirected_edges = _compute_exact_edges(
        pairs,
        world_points,
        world_normals,
        source_pixels,
        depths,
        camera_normals,
        rgbs,
        textures,
        intrinsics,
        poses,
        config,
    )
    indptr, indices, scores, kept_edges = _symmetric_topk_csr(
        undirected_edges, n_nodes, config.top_k
    )
    degree = np.diff(indptr)

    elapsed = time.perf_counter() - started
    stats = {
        **candidate_stats,
        "n_frames": int(n_frames),
        "n_positions": int(len(position_centers)),
        "n_nodes": int(n_nodes),
        "raw_edge_count": int(len(undirected_edges)),
        "kept_undirected_edge_count": int(len(kept_edges)),
        "degree_min": int(degree.min()),
        "degree_median": float(np.median(degree)),
        "degree_mean": float(degree.mean()),
        "degree_p90": float(np.percentile(degree, 90)),
        "degree_max": int(degree.max(initial=0)),
        "isolated_node_fraction": float(np.mean(degree == 0)),
        "elapsed_seconds": float(elapsed),
    }

    _atomic_savez(
        output_path,
        format_version=np.asarray(FORMAT_VERSION),
        building=np.asarray(building),
        source_h5=np.asarray(str(source_path)),
        config_json=np.asarray(_config_json(config)),
        config_hash=np.asarray(_config_hash(config)),
        stats_json=np.asarray(
            json.dumps(stats, sort_keys=True, separators=(",", ":"))
        ),
        is_metric=np.bool_(True),
        depth_unit=np.asarray("meter"),
        n_frames=np.int32(n_frames),
        n_positions=np.int32(len(position_centers)),
        n_nodes=np.int32(n_nodes),
        source_ids=source_ids,
        node_position_ids=node_position_ids,
        centers=centers.astype(np.float32),
        optical_axes=axes.astype(np.float32),
        position_centers=position_centers,
        position_source_view_counts=position_counts,
        point_ids=frame_point_ids,
        view_ids=frame_view_ids,
        indptr=indptr,
        indices=indices,
        scores=scores,
        edges=kept_edges,
        edge_score_columns=np.asarray(
            [
                "source_node",
                "target_node",
                "mutual_geometric_mean",
                "source_to_target",
                "target_to_source",
                "source_to_target_photometric_ratio",
                "target_to_source_photometric_ratio",
                "source_to_target_appearance_score",
                "target_to_source_appearance_score",
            ]
        ),
    )
    print(
        f"[done] {building}: nodes={n_nodes:,}, pairs={len(pairs):,}, "
        f"edges={len(kept_edges):,}, degree med/mean/max="
        f"{np.median(degree):.0f}/{degree.mean():.1f}/{degree.max()}, "
        f"isolated={np.mean(degree == 0):.2%}, "
        f"elapsed={elapsed / 60:.1f} min -> {output_path}",
        flush=True,
    )
    return {
        "building": building,
        "status": "built",
        "path": str(output_path),
        "stats": stats,
    }


def _list_buildings(root, explicit):
    if explicit:
        buildings = [
            item.strip() for item in explicit.split(",") if item.strip()
        ]
    else:
        buildings = sorted(
            path.stem
            for path in Path(root).glob("*.h5")
            if not path.name.startswith((".", "cached_metadata"))
        )
    if not buildings:
        raise RuntimeError(f"no Taskonomy buildings found under {root}")
    return buildings


def _worker(payload):
    try:
        return build_one(**payload)
    except Exception as error:
        traceback.print_exc()
        return {
            "building": payload["building"],
            "status": "failed",
            "error": f"{type(error).__name__}: {error}",
        }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--buildings",
        default="",
        help="comma-separated building names; empty means all *.h5",
    )
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel buildings; each worker can use several hundred MB",
    )
    parser.add_argument("--overwrite", action="store_true")

    parser.add_argument("--position-tolerance-m", type=float, default=1e-4)
    parser.add_argument("--max-views-per-position", type=int, default=16)
    parser.add_argument("--graph-resolution", type=int, default=128)
    parser.add_argument("--exact-stride", type=int, default=4)
    parser.add_argument("--exact-max-points", type=int, default=2048)
    parser.add_argument("--coarse-stride", type=int, default=8)
    parser.add_argument("--voxel-size-m", type=float, default=0.75)
    parser.add_argument("--max-voxel-views", type=int, default=96)
    parser.add_argument("--min-shared-voxels", type=int, default=2)
    parser.add_argument("--radius-m", type=float, default=10.0)
    parser.add_argument("--candidates-per-position", type=int, default=4)
    parser.add_argument("--max-local-candidates", type=int, default=192)
    parser.add_argument("--max-global-candidates", type=int, default=64)
    parser.add_argument(
        "--global-candidates-per-position", type=int, default=2
    )
    parser.add_argument(
        "--normal-depth-jump-abs-m", type=float, default=0.05
    )
    parser.add_argument(
        "--normal-depth-jump-rel", type=float, default=0.03
    )
    parser.add_argument("--point-tolerance-m", type=float, default=0.05)
    parser.add_argument("--plane-tolerance-m", type=float, default=0.03)
    parser.add_argument("--normal-cosine-min", type=float, default=0.75)
    parser.add_argument("--min-directed-score", type=float, default=0.05)
    parser.add_argument("--color-l1-threshold", type=float, default=40.0)
    parser.add_argument("--texture-std-min", type=float, default=4.0)
    parser.add_argument("--min-photometric-ratio", type=float, default=0.50)
    parser.add_argument("--min-appearance-score", type=float, default=0.005)
    parser.add_argument("--min-score", type=float, default=0.05)
    parser.add_argument("--top-k", type=int, default=96)
    args = parser.parse_args(argv)

    if args.num_shards <= 0:
        parser.error("--num-shards must be > 0")
    if not 0 <= args.shard_id < args.num_shards:
        parser.error("--shard-id must be in [0, num-shards)")
    if args.workers <= 0:
        parser.error("--workers must be > 0")

    config = BuildConfig(
        position_tolerance_m=args.position_tolerance_m,
        max_views_per_position=args.max_views_per_position,
        graph_resolution=args.graph_resolution,
        exact_stride=args.exact_stride,
        exact_max_points=args.exact_max_points,
        coarse_stride=args.coarse_stride,
        voxel_size_m=args.voxel_size_m,
        max_voxel_views=args.max_voxel_views,
        min_shared_voxels=args.min_shared_voxels,
        radius_m=args.radius_m,
        candidates_per_position=args.candidates_per_position,
        max_local_candidates=args.max_local_candidates,
        max_global_candidates=args.max_global_candidates,
        global_candidates_per_position=args.global_candidates_per_position,
        normal_depth_jump_abs_m=args.normal_depth_jump_abs_m,
        normal_depth_jump_rel=args.normal_depth_jump_rel,
        point_tolerance_m=args.point_tolerance_m,
        plane_tolerance_m=args.plane_tolerance_m,
        normal_cosine_min=args.normal_cosine_min,
        min_directed_score=args.min_directed_score,
        color_l1_threshold=args.color_l1_threshold,
        texture_std_min=args.texture_std_min,
        min_photometric_ratio=args.min_photometric_ratio,
        min_appearance_score=args.min_appearance_score,
        min_score=args.min_score,
        top_k=args.top_k,
    )
    config.validate()

    buildings = _list_buildings(args.root, args.buildings)
    buildings = [
        building
        for index, building in enumerate(buildings)
        if index % args.num_shards == args.shard_id
    ]
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    print(
        f"[taskonomy-covis] buildings={len(buildings)}, "
        f"shard={args.shard_id}/{args.num_shards}, workers={args.workers}, "
        f"config={_config_hash(config)}, out={args.out_dir}",
        flush=True,
    )

    payloads = [
        {
            "root": args.root,
            "out_dir": args.out_dir,
            "building": building,
            "config": config,
            "overwrite": args.overwrite,
        }
        for building in buildings
    ]
    if args.workers == 1:
        results = [_worker(payload) for payload in payloads]
    else:
        results = []
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers
        ) as executor:
            futures = [executor.submit(_worker, payload) for payload in payloads]
            for done, future in enumerate(
                concurrent.futures.as_completed(futures), start=1
            ):
                result = future.result()
                results.append(result)
                print(
                    f"[progress] {done}/{len(futures)} "
                    f"{result['building']}={result['status']}",
                    flush=True,
                )

    manifest = {
        "format_version": FORMAT_VERSION,
        "root": args.root,
        "out_dir": args.out_dir,
        "config": asdict(config),
        "config_hash": _config_hash(config),
        "num_shards": args.num_shards,
        "shard_id": args.shard_id,
        "results": results,
    }
    manifest_path = (
        Path(args.out_dir)
        / f"manifest_shard{args.shard_id:04d}-of-{args.num_shards:04d}.json"
    )
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    failures = [item for item in results if item["status"] == "failed"]
    print(
        f"[taskonomy-covis] complete: "
        f"built={sum(x['status'] == 'built' for x in results)}, "
        f"skip={sum(x['status'] == 'skip' for x in results)}, "
        f"failed={len(failures)}; manifest={manifest_path}",
        flush=True,
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
