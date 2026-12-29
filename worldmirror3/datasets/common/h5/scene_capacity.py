"""Scene/index capacity introspection shared by training and dataset tools.

The H5 loaders expose several different indexing schemes (start positions,
scene indices, groups, pre-sampled sets, and x10 virtual oversampling).  Tiered
sampling needs one conservative quantity for every dataset index: the number
of unique views the corresponding scene/group can provide before padding.

This module intentionally reads already-built metadata only.  The one
exception is a lightweight ``node_ids`` count from an existing covisibility
sidecar when a loader's in-memory set contains only the small construction
window rather than the complete scene.
"""

from __future__ import annotations

import os.path as osp
from typing import Any

import numpy as np

from wm_common.data.sampling import unique_first_balanced_pad


def get_scene_count(dataset: Any) -> int:
    if hasattr(dataset, "_viewer_scenes"):
        return len(dataset._viewer_scenes)
    if getattr(dataset, "_viewer_is_flat", False):
        return 1
    if hasattr(dataset, "sequence_list") and isinstance(
        getattr(dataset, "metadata", None), dict
    ):
        return len(dataset.sequence_list)
    if hasattr(dataset, "scene_list"):
        return len(dataset.scene_list)
    if hasattr(dataset, "all_scenes") and not hasattr(dataset, "scenes"):
        return len(getattr(dataset, "_packed_scene_ids", dataset.all_scenes))
    if hasattr(dataset, "data_dict") and not hasattr(dataset, "scenes"):
        return len(dataset.data_dict)
    if hasattr(dataset, "scenes"):
        return len(dataset.scenes)
    if hasattr(dataset, "img_names") and not hasattr(dataset, "scenes"):
        return 1
    return len(dataset)


def get_scene_keys(dataset: Any):
    cached = getattr(dataset, "_capacity_scene_keys", None)
    if cached is not None:
        return cached
    if hasattr(dataset, "_viewer_scenes"):
        keys = dataset._viewer_scenes
    elif getattr(dataset, "_viewer_is_flat", False):
        keys = ["(all images)"]
    elif hasattr(dataset, "sequence_list") and isinstance(
        getattr(dataset, "metadata", None), dict
    ):
        keys = list(dataset.sequence_list)
    elif hasattr(dataset, "scene_list"):
        keys = dataset.scene_list
    elif hasattr(dataset, "all_scenes") and not hasattr(dataset, "scenes"):
        packed = getattr(dataset, "_packed_scene_ids", None)
        keys = (
            [dataset.all_scenes[int(i)] for i in packed]
            if packed is not None
            else dataset.all_scenes
        )
    elif hasattr(dataset, "data_dict") and not hasattr(dataset, "scenes"):
        keys = sorted(dataset.data_dict.keys())
    elif hasattr(dataset, "scenes"):
        keys = (
            list(dataset.scenes.keys())
            if isinstance(dataset.scenes, dict)
            else dataset.scenes
        )
    elif hasattr(dataset, "img_names"):
        keys = ["(all images)"]
    else:
        keys = list(range(len(dataset)))
    dataset._capacity_scene_keys = keys
    return keys


def get_oversample_factor(dataset: Any) -> int:
    ds_len = len(dataset)
    if (
        hasattr(dataset, "groups")
        and not hasattr(dataset, "start_img_ids")
        and not hasattr(dataset, "scope")
        and len(dataset.groups) > 0
        and ds_len % len(dataset.groups) == 0
    ):
        factor = ds_len // len(dataset.groups)
        if factor > 1:
            return int(factor)
    if hasattr(dataset, "start_img_ids"):
        n = len(dataset.start_img_ids)
        if n > 0 and ds_len % n == 0:
            factor = ds_len // n
            if factor > 1:
                return int(factor)
    return 1


def _scene_index_mapping(values) -> dict[int, list[int]]:
    arr = np.asarray(values, dtype=np.int64)
    mapping: dict[int, list[int]] = {}
    for sid in np.unique(arr):
        mapping[int(sid)] = np.flatnonzero(arr == sid).tolist()
    return mapping


def find_indices_for_scene(dataset: Any, scene_idx: int) -> list[int]:
    """Return dataset indices associated with one scene.

    For virtually oversampled datasets the returned indices point at the first
    virtual copy; ``build_unique_view_capacity_vector`` expands all copies.
    """

    oversample = get_oversample_factor(dataset)
    if hasattr(dataset, "_viewer_sceneids"):
        mapping = getattr(dataset, "_capacity_viewer_scene_map", None)
        if mapping is None:
            mapping = _scene_index_mapping(dataset._viewer_sceneids)
            dataset._capacity_viewer_scene_map = mapping
        return mapping.get(scene_idx, [])
    if getattr(dataset, "_viewer_is_flat", False):
        return list(range(len(dataset)))
    if hasattr(dataset, "sequence_list") and isinstance(
        getattr(dataset, "metadata", None), dict
    ):
        return [scene_idx] if scene_idx < len(dataset) else []

    if hasattr(dataset, "all_ref_imgs") and hasattr(dataset, "scene_list"):
        mapping = getattr(dataset, "_capacity_ref_scene_map", None)
        if mapping is None:
            mapping = {}
            for i, (key, _) in enumerate(dataset.all_ref_imgs):
                mapping.setdefault(key, []).append(i)
            dataset._capacity_ref_scene_map = mapping
        return mapping.get(dataset.scene_list[scene_idx], [])

    if (
        hasattr(dataset, "all_ref_imgs")
        and hasattr(dataset, "data_dict")
        and not hasattr(dataset, "scene_list")
    ):
        mapping = getattr(dataset, "_capacity_ref_scene_map", None)
        if mapping is None:
            mapping = {}
            for i, (key, _) in enumerate(dataset.all_ref_imgs):
                mapping.setdefault(key, []).append(i)
            dataset._capacity_ref_scene_map = mapping
        keys = get_scene_keys(dataset)
        return mapping.get(keys[scene_idx], []) if scene_idx < len(keys) else []

    if hasattr(dataset, "sets") and hasattr(dataset, "all_scenes"):
        mapping = getattr(dataset, "_capacity_set_scene_map", None)
        if mapping is None:
            mapping = _scene_index_mapping(
                np.asarray(dataset.sets)[:, 0].astype(np.int64)
            )
            dataset._capacity_set_scene_map = mapping
        packed = getattr(dataset, "_packed_scene_ids", None)
        actual = int(packed[scene_idx]) if packed is not None else scene_idx
        return mapping.get(actual, [])

    if (
        hasattr(dataset, "images")
        and hasattr(dataset, "scene_img_list")
        and isinstance(dataset.scene_img_list, dict)
        and hasattr(dataset, "scenes")
    ):
        scene_name = dataset.scenes[scene_idx]
        # MP3D/Habitat image tuples carry the scene name in position zero.
        return [
            i
            for i, item in enumerate(dataset.images)
            if isinstance(item, (tuple, list)) and item and item[0] == scene_name
        ]

    if hasattr(dataset, "scope") and hasattr(dataset, "sceneids"):
        mapping = getattr(dataset, "_capacity_scope_scene_map", None)
        if mapping is None:
            mapping = _scene_index_mapping(dataset.sceneids)
            dataset._capacity_scope_scene_map = mapping
        return mapping.get(scene_idx, [])

    if (
        hasattr(dataset, "groups")
        and hasattr(dataset, "sceneids")
        and not hasattr(dataset, "start_img_ids")
    ):
        mapping = getattr(dataset, "_capacity_group_scene_map", None)
        if mapping is None:
            mapping = {}
            for group_idx, group in enumerate(dataset.groups):
                if len(group) == 0:
                    continue
                first = int(group[0])
                if first < len(dataset.sceneids):
                    sid = int(dataset.sceneids[first])
                    mapping.setdefault(sid, []).append(group_idx)
            dataset._capacity_group_scene_map = mapping
        base = mapping.get(scene_idx, [])
        return [i * oversample for i in base] if oversample > 1 else base

    if hasattr(dataset, "start_img_ids") and hasattr(dataset, "scenes"):
        start_ids = dataset.start_img_ids
        if len(start_ids) and isinstance(
            start_ids[0], (tuple, list, np.ndarray)
        ):
            target = dataset.scenes[scene_idx]
            base = [
                i for i, item in enumerate(start_ids) if len(item) and item[0] == target
            ]
        elif hasattr(dataset, "scene_img_list") and isinstance(
            dataset.scene_img_list, list
        ):
            scene_ids = set(np.asarray(dataset.scene_img_list[scene_idx]).tolist())
            base = np.flatnonzero(
                np.isin(np.asarray(start_ids), list(scene_ids))
            ).tolist()
        else:
            base = []
        return [i * oversample for i in base] if oversample > 1 else base

    if hasattr(dataset, "sceneids"):
        mapping = getattr(dataset, "_capacity_sceneid_map", None)
        if mapping is None:
            mapping = _scene_index_mapping(dataset.sceneids)
            dataset._capacity_sceneid_map = mapping
        return [i for i in mapping.get(scene_idx, []) if i < len(dataset)]

    if hasattr(dataset, "img_names") and get_scene_count(dataset) == 1:
        return list(range(len(dataset)))
    return [scene_idx] if scene_idx < len(dataset) else []


def _covis_node_count(dataset: Any, scene_idx: int) -> int | None:
    cache = getattr(dataset, "_capacity_covis_node_counts", None)
    if cache is None:
        cache = {}
        dataset._capacity_covis_node_counts = cache
    if int(scene_idx) in cache:
        return cache[int(scene_idx)]

    root = getattr(dataset, "ROOT", None)
    dirname = getattr(dataset, "covis_dirname", None)
    if not root or not dirname:
        return None
    keys = get_scene_keys(dataset)
    if scene_idx >= len(keys):
        return None
    key = keys[scene_idx]
    if isinstance(key, (tuple, list)):
        rel = osp.join(*(str(x) for x in key))
    else:
        rel = str(key).replace(" ", "/")
    rel = osp.splitext(rel)[0]
    path = osp.join(root, dirname, rel + ".npz")
    if not osp.isfile(path):
        cache[int(scene_idx)] = None
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            count = int(len(data["node_ids"])) if "node_ids" in data else None
            cache[int(scene_idx)] = count
            return count
    except (OSError, ValueError, KeyError):
        cache[int(scene_idx)] = None
        return None


def get_scene_image_count(dataset: Any, scene_idx: int) -> int:
    if hasattr(dataset, "_viewer_sceneids"):
        return int(
            np.count_nonzero(
                np.asarray(dataset._viewer_sceneids, dtype=np.int64) == scene_idx
            )
        )
    if getattr(dataset, "_viewer_is_flat", False):
        return len(getattr(dataset, "img_names", []))
    if hasattr(dataset, "num_frames_list") and scene_idx < len(
        dataset.num_frames_list
    ):
        return max(1, int(dataset.num_frames_list[scene_idx]))
    if hasattr(dataset, "sequence_list") and isinstance(
        getattr(dataset, "metadata", None), dict
    ):
        return max(1, len(dataset.metadata.get(dataset.sequence_list[scene_idx], [])))
    if hasattr(dataset, "scene_list") and isinstance(
        getattr(dataset, "scenes", None), dict
    ):
        return max(1, len(dataset.scenes.get(dataset.scene_list[scene_idx], [])))
    if hasattr(dataset, "data_dict") and not hasattr(dataset, "scenes"):
        key = get_scene_keys(dataset)[scene_idx]
        return max(1, len(dataset.data_dict[key].get("basenames", [])))
    if hasattr(dataset, "sets") and hasattr(dataset, "all_scenes"):
        covis_count = _covis_node_count(dataset, scene_idx)
        if covis_count:
            return covis_count
        indices = find_indices_for_scene(dataset, scene_idx)
        return max(1, len(indices))
    if (
        hasattr(dataset, "scene_img_list")
        and isinstance(dataset.scene_img_list, dict)
        and hasattr(dataset, "scenes")
    ):
        return max(1, len(dataset.scene_img_list.get(dataset.scenes[scene_idx], [])))
    if hasattr(dataset, "scene_img_list") and isinstance(
        dataset.scene_img_list, list
    ):
        return max(1, len(dataset.scene_img_list[scene_idx]))
    indices = find_indices_for_scene(dataset, scene_idx)
    return max(1, len(indices))


def _expand_virtual_indices(
    indices: list[int], oversample: int, dataset_len: int
) -> list[int]:
    if oversample <= 1:
        return [i for i in indices if 0 <= i < dataset_len]
    expanded: list[int] = []
    for first in indices:
        expanded.extend(
            i for i in range(first, min(first + oversample, dataset_len))
        )
    return expanded


def build_unique_view_capacity_vector(dataset: Any) -> np.ndarray:
    """Return an ``int64[len(dataset)]`` vector of unique-view capacities."""

    # Loaders with a non-standard public index may expose an exact metadata
    # mapping before the generic layout heuristics run.
    explicit_provider = getattr(
        dataset, "_build_explicit_unique_view_capacities", None
    )
    if callable(explicit_provider):
        explicit = np.asarray(explicit_provider(), dtype=np.int64)
        # The provider may activate group-specific metadata, changing the
        # public length. Validate against the post-activation index.
        dataset_len = len(dataset)
        if explicit.ndim != 1 or len(explicit) != dataset_len:
            raise ValueError(
                "explicit unique-view capacity provider returned shape "
                f"{explicit.shape}, expected ({dataset_len},)"
            )
        explicit = np.maximum(1, explicit)
        dataset._unique_view_capacity_vector = explicit
        return explicit

    dataset_len = len(dataset)
    if dataset_len == 0:
        return np.empty(0, dtype=np.int64)
    cached = getattr(dataset, "_unique_view_capacity_vector", None)
    if isinstance(cached, np.ndarray) and len(cached) == dataset_len:
        return cached

    default = max(1, int(getattr(dataset, "num_views", 1) or 1))
    capacities = np.full(dataset_len, default, dtype=np.int64)
    assigned = np.zeros(dataset_len, dtype=bool)
    oversample = get_oversample_factor(dataset)

    # MP3D-style overlap pools: capacity is anchor-specific and can be much
    # smaller than the scene image count.
    if (
        hasattr(dataset, "overlaps")
        and isinstance(dataset.overlaps, dict)
        and hasattr(dataset, "images")
        and len(dataset.images) == dataset_len
    ):
        source_counts = {}
        for scene, overlap in dataset.overlaps.items():
            overlap = np.asarray(overlap)
            valid = overlap[
                (overlap[:, 2] > 0.01) & (overlap[:, 2] < 1.0)
            ]
            source_counts[scene] = (
                np.bincount(valid[:, 0].astype(np.int64))
                if len(valid)
                else np.zeros(0, dtype=np.int64)
            )
        for i, item in enumerate(dataset.images):
            scene, local_idx = item[0], int(item[1])
            counts = source_counts.get(scene, np.zeros(0, dtype=np.int64))
            capacities[i] = 1 + (
                int(counts[local_idx]) if local_idx < len(counts) else 0
            )
        dataset._unique_view_capacity_vector = capacities
        return capacities

    # BlendedMVS-style adjacency: use the connected component of each anchor,
    # not the scene's total basename count.
    if (
        hasattr(dataset, "all_ref_imgs")
        and hasattr(dataset, "data_dict")
        and all(
            isinstance(payload, dict) and "score_matrix" in payload
            for payload in dataset.data_dict.values()
        )
    ):
        per_scene = {}
        for scene, payload in dataset.data_dict.items():
            adjacency = payload["score_matrix"]
            parent = list(range(len(adjacency)))

            def root(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            def union(a, b):
                ra, rb = root(a), root(b)
                if ra != rb:
                    parent[rb] = ra

            for source, neighbors in enumerate(adjacency):
                for neighbor in neighbors:
                    target = int(neighbor[0])
                    if 0 <= target < len(parent):
                        union(source, target)
            labels = [root(i) for i in range(len(parent))]
            counts = {}
            for label in labels:
                counts[label] = counts.get(label, 0) + 1
            per_scene[scene] = [counts[label] for label in labels]

        for i, (scene, ref_idx) in enumerate(dataset.all_ref_imgs):
            scene_caps = per_scene.get(scene, [])
            ref_idx = int(ref_idx)
            capacities[i] = (
                scene_caps[ref_idx] if ref_idx < len(scene_caps) else default
            )
        dataset._unique_view_capacity_vector = capacities
        return capacities

    # Fast path for the dominant H5 layout. Avoid O(num_scenes * num_starts)
    # repeated np.isin scans when hundreds of thousands of start positions are
    # present.
    if (
        hasattr(dataset, "start_img_ids")
        and hasattr(dataset, "sceneids")
        and hasattr(dataset, "scene_img_list")
    ):
        start_arr = np.asarray(dataset.start_img_ids)
        if start_arr.ndim == 1 and np.issubdtype(start_arr.dtype, np.integer):
            sceneids = np.asarray(dataset.sceneids, dtype=np.int64)
            if len(start_arr) == 0:
                base_caps = np.empty(0, dtype=np.int64)
            else:
                start_sceneids = sceneids[start_arr.astype(np.int64)]
                if isinstance(dataset.scene_img_list, list):
                    per_scene = np.asarray(
                        [len(x) for x in dataset.scene_img_list],
                        dtype=np.int64,
                    )
                else:
                    per_scene = np.bincount(sceneids)
                base_caps = per_scene[start_sceneids]
            expanded = (
                np.repeat(base_caps, oversample)
                if oversample > 1
                else base_caps
            )
            if len(expanded) == dataset_len:
                capacities[:] = np.maximum(1, expanded)
                dataset._unique_view_capacity_vector = capacities
                return capacities

    # Group-indexed datasets need group capacity, not number of groups in scene.
    if hasattr(dataset, "scope") and hasattr(dataset, "groups"):
        ends = np.append(np.asarray(dataset.scope)[1:], len(dataset.groups))
        spans = ends - np.asarray(dataset.scope)
        n = min(len(spans), dataset_len)
        capacities[:n] = np.maximum(1, spans[:n]).astype(np.int64)
        assigned[:n] = True
    elif (
        hasattr(dataset, "groups")
        and not hasattr(dataset, "start_img_ids")
        and len(dataset.groups) > 0
    ):
        for group_idx, group in enumerate(dataset.groups):
            cap = max(1, len(group))
            first = group_idx * oversample
            stop = min(first + oversample, dataset_len)
            capacities[first:stop] = cap
            assigned[first:stop] = True

    # Pre-sampled sets are conservative unless a complete covis sidecar exists.
    if hasattr(dataset, "sets") and hasattr(dataset, "all_scenes"):
        packed = getattr(dataset, "_packed_scene_ids", None)
        scene_to_public = (
            {int(actual): i for i, actual in enumerate(packed)}
            if packed is not None
            else {}
        )
        for i, row in enumerate(np.asarray(dataset.sets)):
            actual_scene = int(row[0])
            public_scene = scene_to_public.get(actual_scene, actual_scene)
            covis_count = _covis_node_count(dataset, public_scene)
            cap = covis_count or len(np.unique(np.asarray(row[1:], dtype=np.int64)))
            capacities[i] = max(1, int(cap))
            assigned[i] = True

    if assigned.all():
        dataset._unique_view_capacity_vector = capacities
        return capacities

    for scene_idx in range(get_scene_count(dataset)):
        indices = _expand_virtual_indices(
            find_indices_for_scene(dataset, scene_idx), oversample, dataset_len
        )
        if not indices:
            continue
        cap = get_scene_image_count(dataset, scene_idx)
        # Preserve more precise group/set capacities assigned above.
        target = np.asarray(indices, dtype=np.int64)
        unset = target[~assigned[target]]
        capacities[unset] = max(1, int(cap))
        assigned[unset] = True

    dataset._unique_view_capacity_vector = capacities
    return capacities
