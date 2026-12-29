"""H5-backed Taskonomy multi-view loader.

Drop-in replacement for `Taskonomy_Multi`
when the dataset has been packed by
``python -m wm_common.datasets multiview taskonomy``.

Layout expected (one H5 per building, ~537 files)::

    {ROOT}/<building>.h5
        attrs:
            dataset_name="taskonomy", format_version=...
            building=<str>, num_frames=N
            height_rgb=W=512, width_rgb=H=512
            height_depth=512, width_depth=512
            depth_scale=512.0, rgb_jpeg_quality=int
            has_gt_normal=bool
            is_metric=True, edge_filter_applied=False
            sky_sentinel="none", depth_unit="meter",
            invalid_sentinel="zero", depth_density="dense"
        datasets:
            point_ids        str[N]
            view_ids         str[N]
            rgb              vlen[uint8]      JPEG bytes
            depth_clean      f16[N,H,W]       metres (0 = invalid)
            gt_normal        f16[N,H,W,3]     (optional) OpenCV normal in [-1,1]
            intrinsics       f32[N,3,3]
            poses            f32[N,4,4]       c2w (OpenCV)

Camera convention: OpenCV c2w (converted to OpenCV at pack time).
Depth: metric metres; 0 = invalid.  ``is_metric=True``.
"""
import json
import os
import os.path as osp

import h5py
import hdf5plugin  # noqa: F401  (registers Blosc2)
import numpy as np
from wm_common.data.storage.frames import CorruptRGB, FrameReader

from worldmirror3.datasets.common.multiview_dataset import MultiViewDataset
from worldmirror3.datasets.common.h5.views import copy_view
from worldmirror3.datasets.loaders.taskonomy_covis import (
    TaskonomyCovisGraph,
    sample_balanced_covis_adaptive,
)
from worldmirror3.datasets.common.io_utils import load_or_build_cache


# -----------------------------------------------------------------------------
from wm_common.data.storage.handles import H5FileCache


class Taskonomy_H5_Multi(MultiViewDataset):
    """H5-backed Taskonomy loader. Drop-in replacement for ``Taskonomy_Multi``.

    Pattern A indexing (start_img_ids / sceneids / scene_img_list) is preserved
    so that ``extract_view_sequence`` semantics match the original loader.

    Args:
        ROOT: H5 root.
        video, max_interval, nvs_sample : same as Taskonomy_Multi.
    """

    DEPTH_SCALE = 512.0
    _DEFAULT_VIDEO_PROB = 0.3
    _DEFAULT_SAMPLE_PROBS = {"covis": 1.0}

    def __init__(
        self,
        *args,
        ROOT,
        video=False,
        max_interval=20,
        nvs_sample=True,
        spatial_sampling=True,
        spatial_pool_factor=4,
        spatial_video_prob=0.0,
        sample_probs=None,
        covis_dirname="covis",
        covis_min_score=0.25,
        covis_fallback_min_score=0.20,
        covis_max_views_per_position=5,
        covis_adaptive_max_views_per_position=16,
        covis_small_max_diameter_m=12.0,
        covis_large_max_diameter_m=18.0,
        covis_large_view_threshold=96,
        covis_max_attempts=256,
        covis_anchor_attempts=32,
        covis_cache_size=16,
        video_prob=None,
        block_shuffle=None,
        fix_interval_prob=None,
        **kwargs,
    ):
        self.ROOT = ROOT
        self.video = video
        self.max_interval = max_interval
        self.is_metric = True
        self.nvs_sample = nvs_sample
        # Point-level spatial-locality sampling.
        # Taskonomy has ~20 views per point_id (a 360-degree sweep at the same
        # location) and points are scattered across a whole building. Selecting
        # by frame-index or camera-center distance alone will either scramble
        # across the building or collapse into a single point's rotational
        # sweep. Instead: pick K near-by *points*, then pick ONE random view
        # from each point. See _sample_point_local.
        self.spatial_sampling = bool(spatial_sampling)
        self.spatial_pool_factor = int(spatial_pool_factor)
        self.spatial_video_prob = float(spatial_video_prob)
        self.sample_probs = (
            dict(sample_probs)
            if sample_probs
            else dict(self._DEFAULT_SAMPLE_PROBS)
        )
        self.covis_dirname = str(covis_dirname)
        self.covis_min_score = float(covis_min_score)
        self.covis_fallback_min_score = float(
            covis_fallback_min_score
        )
        self.covis_max_views_per_position = int(
            covis_max_views_per_position
        )
        self.covis_adaptive_max_views_per_position = int(
            covis_adaptive_max_views_per_position
        )
        self.covis_small_max_diameter_m = float(
            covis_small_max_diameter_m
        )
        self.covis_large_max_diameter_m = float(
            covis_large_max_diameter_m
        )
        self.covis_large_view_threshold = int(
            covis_large_view_threshold
        )
        self.covis_max_attempts = int(covis_max_attempts)
        self.covis_anchor_attempts = int(covis_anchor_attempts)
        self.covis_cache_size = int(covis_cache_size)
        super().__init__(*args, **kwargs)

        self.video_prob = video_prob if video_prob is not None else self._DEFAULT_VIDEO_PROB
        self.block_shuffle = block_shuffle if block_shuffle is not None else 25
        self.fix_interval_prob = fix_interval_prob if fix_interval_prob is not None else 0.5
        self._load_data()
        self._h5_cache = None  # lazy-init per worker
        # Per-worker cache: building_idx -> (point_labels, point_mean_centers,
        #                                    views_by_point_lookup)
        self._point_meta_cache = None
        # Per-worker LRU: building name -> compact NPZ graph.
        self._covis_cache = None
        self._covis_lru = None

    # ------------------------------------------------------------------ meta
    def _cache_path(self):
        if self.num_views <= 24:
            return osp.join(self.ROOT, "cached_metadata_taskonomy_h5.json")
        return osp.join(
            self.ROOT, f"cached_metadata_taskonomy_h5_{self.num_views}views.json"
        )

    def _load_data(self):
        cache_file = self._cache_path()

        def _load(path):
            with open(path, "r") as f:
                cached = json.load(f)
            if cached.get("version") != 1 or cached.get("root") != self.ROOT:
                raise ValueError("cache version/root mismatch")
            self._restore_from_cache(cached)

        load_or_build_cache(
            cache_file,
            _load,
            self._scan_h5_root,
            self._save_cache,
            name="Taskonomy_H5",
        )

    def _scan_h5_root(self):
        """Open each <building>.h5, read attrs+ids only (no image arrays)."""
        cut_off = self.num_views if not self.allow_repeat else max(self.num_views // 3, 3)

        cand = sorted(
            fn for fn in os.listdir(self.ROOT)
            if fn.endswith(".h5") and not fn.startswith("cached_metadata")
        )

        buildings = []
        building_num_frames = []
        per_building_pids = []
        per_building_vids = []

        for fname in cand:
            path = osp.join(self.ROOT, fname)
            building = fname[:-3]
            try:
                with h5py.File(path, "r", locking=False) as f:
                    n = int(f.attrs.get("num_frames", f["intrinsics"].shape[0]))
                    pids = [
                        x.decode("utf-8") if isinstance(x, bytes) else str(x)
                        for x in f["point_ids"][:]
                    ]
                    vids = [
                        x.decode("utf-8") if isinstance(x, bytes) else str(x)
                        for x in f["view_ids"][:]
                    ]
            except Exception as e:
                print(f"[Taskonomy_H5] skip {path}: {e}")
                continue

            if n < cut_off:
                continue

            buildings.append(building)
            building_num_frames.append(int(n))
            per_building_pids.append(pids)
            per_building_vids.append(vids)

        # Build flat index (Pattern A)
        self.buildings = buildings
        self.scenes = buildings  # alias for viewer compatibility
        self.sceneids = []
        self.view_point_ids = []
        self.view_view_ids = []
        self.building_start = []
        self.building_count = []
        self.start_img_ids = []
        self.scene_img_list = []

        offset = 0
        for b_idx, (building, n) in enumerate(zip(buildings, building_num_frames)):
            self.building_start.append(offset)
            self.building_count.append(n)
            img_ids = list(range(offset, offset + n))
            self.scene_img_list.append(img_ids)
            start_ids = img_ids[: n - cut_off + 1]
            self.start_img_ids.extend(start_ids)
            self.sceneids.extend([b_idx] * n)
            self.view_point_ids.extend(per_building_pids[b_idx])
            self.view_view_ids.extend(per_building_vids[b_idx])
            offset += n

        self.sceneids = np.array(self.sceneids, dtype=np.int64)
        self.building_start = np.array(self.building_start, dtype=np.int64)
        self.building_count = np.array(self.building_count, dtype=np.int64)
        self.start_img_ids = np.array(self.start_img_ids, dtype=np.int64)
        self.scene_img_list = [np.array(x, dtype=np.int64) for x in self.scene_img_list]
        self._total_views = int(offset)

    def _restore_from_cache(self, cached):
        self.buildings = cached["buildings"]
        self.scenes = self.buildings  # alias
        self.sceneids = np.array(cached["sceneids"], dtype=np.int64)
        self.view_point_ids = cached["view_point_ids"]
        self.view_view_ids = cached["view_view_ids"]
        self.building_start = np.array(cached["building_start"], dtype=np.int64)
        self.building_count = np.array(cached["building_count"], dtype=np.int64)
        self.start_img_ids = np.array(cached["start_img_ids"], dtype=np.int64)
        self.scene_img_list = [
            np.array(x, dtype=np.int64) for x in cached["scene_img_list"]
        ]
        self._total_views = int(self.building_count.sum())

    def _save_cache(self, tmp_path):
        data = {
            "version": 1,
            "root": self.ROOT,
            "buildings": self.buildings,
            "sceneids": self.sceneids.tolist(),
            "view_point_ids": self.view_point_ids,
            "view_view_ids": self.view_view_ids,
            "building_start": self.building_start.tolist(),
            "building_count": self.building_count.tolist(),
            "start_img_ids": self.start_img_ids.tolist(),
            "scene_img_list": [x.tolist() for x in self.scene_img_list],
        }
        with open(tmp_path, "w") as f:
            json.dump(data, f, separators=(",", ":"))

    # ------------------------------------------------------------------ api
    def __len__(self):
        return len(self.start_img_ids)

    def get_image_num(self):
        return self._total_views

    # ------------------------------------------------------------------ runtime
    def _get_h5(self, path):
        if self._h5_cache is None:
            self._h5_cache = H5FileCache(max_open=8, libver="latest", swmr=False)
        return self._h5_cache.get(path)

    def _local_index(self, view_global_id, building_idx):
        return int(view_global_id) - int(self.building_start[building_idx])

    def _load_point_meta(self, building_idx):
        """Lazy per-worker cache of point-level metadata for a building.

        Returns:
            point_labels:  list[str]    length P, unique point_ids (order-stable)
            point_centers: np.ndarray   (P, 3), mean camera center per point
            point_to_views: list[np.ndarray]  length P, per-point local frame
                            indices (into this building's rgb/depth arrays)

        Poses are read once (a few thousand rows per building, well under 1 MB)
        and aggregated by point. Points with < 2 views are still allowed --
        sampling still works, they just contribute one deterministic view.
        """
        if self._point_meta_cache is None:
            self._point_meta_cache = {}
        cache = self._point_meta_cache
        if building_idx in cache:
            return cache[building_idx]

        building = self.buildings[building_idx]
        h5_path = osp.join(self.ROOT, building + ".h5")
        try:
            f = self._get_h5(h5_path)
            poses = f["poses"][:].astype(np.float32)  # (N, 4, 4) c2w
        except Exception as e:
            print(f"[Taskonomy_H5] point-meta load failed for {building}: {e}")
            cache[building_idx] = None
            return None

        b_start = int(self.building_start[building_idx])
        b_count = int(self.building_count[building_idx])
        pids_this_building = self.view_point_ids[b_start : b_start + b_count]

        # Bucket local indices by point_id, preserving first-seen order.
        buckets = {}
        for local_i, pid in enumerate(pids_this_building):
            buckets.setdefault(pid, []).append(local_i)

        point_labels = list(buckets.keys())
        point_to_views = [np.asarray(buckets[k], dtype=np.int64) for k in point_labels]

        # Mean camera center per point.
        centers = poses[:, :3, 3]
        point_centers = np.stack([centers[idx].mean(axis=0) for idx in point_to_views])

        # Local index -> point index (for anchor lookup).
        local_to_point = np.full(b_count, -1, dtype=np.int64)
        for p_i, idx_arr in enumerate(point_to_views):
            local_to_point[idx_arr] = p_i

        # LRU-lite cap.
        if len(cache) > 64:
            cache.pop(next(iter(cache)))
        cache[building_idx] = (point_labels, point_centers, point_to_views, local_to_point)
        return cache[building_idx]

    def _sample_point_local(self, num_views, start_id, building_idx, rng):
        """Sample num_views by picking near-by *points* then 1 view per point.

        Strategy:
          1. Anchor point = point that owns start_id (already randomized by
             the outer BatchSampler).
          2. Candidate pool = P = num_views * spatial_pool_factor points with
             smallest camera-mean distance to the anchor point (kept as at
             least num_views when possible).
          3. Randomly sample num_views points from that pool. Anchor point is
             always kept.
             * If the building has fewer distinct points than num_views,
               sample WITH REPLACEMENT so the batch is still filled -- but
               with the invariant that within one point we never repeat a
               view. This yields "same location, different orientation"
               samples instead of "same view repeated", which is still a
               valid geometric signal.
          4. For each chosen point, uniformly sample ONE unused view from
             that point's 360-degree sweep.

        Returns (local_view_indices, ordered_video=False) or None only when
        the meta cannot be loaded at all.
        """
        meta = self._load_point_meta(building_idx)
        if meta is None:
            return None
        point_labels, point_centers, point_to_views, local_to_point = meta
        P = len(point_labels)
        if P == 0:
            return None

        b_start = int(self.building_start[building_idx])
        anchor_local = int(start_id) - b_start
        if anchor_local < 0 or anchor_local >= local_to_point.shape[0]:
            return None
        anchor_p = int(local_to_point[anchor_local])
        if anchor_p < 0:
            return None

        # Nearest points to anchor. If P < num_views (rare), use all points.
        d2 = np.sum((point_centers - point_centers[anchor_p][None, :]) ** 2, axis=1)
        pool_size = max(num_views, min(P, num_views * self.spatial_pool_factor))
        pool_size = min(pool_size, P)
        pool_idx = np.argpartition(d2, pool_size - 1)[:pool_size] if pool_size < P \
                   else np.arange(P)

        # Point sampling. Anchor pinned first; the rest is without-replacement
        # from the pool. If the pool has < num_views points (small building),
        # fill the remaining slots with random draws from the same pool
        # (with replacement) -- the per-point unused-view tracking below then
        # guarantees no duplicate views end up in the batch.
        pool_ids = pool_idx.tolist()
        chosen_points = [anchor_p]
        remaining_pool = [int(p) for p in pool_ids if int(p) != anchor_p]
        rng.shuffle(remaining_pool)
        chosen_points.extend(remaining_pool[: num_views - 1])
        while len(chosen_points) < num_views:
            chosen_points.append(int(pool_ids[int(rng.integers(0, len(pool_ids)))]))

        # One random UNUSED view per chosen point.
        # unused_by_point maps p -> list of local view indices not yet picked.
        # Starting a fresh list per invocation is O(views/point) ~= 20, fine.
        unused_by_point = {}
        local_view_ids = []
        for p in chosen_points:
            if p not in unused_by_point:
                unused_by_point[p] = list(map(int, point_to_views[p].tolist()))
            avail = unused_by_point[p]
            if not avail:
                # Point genuinely exhausted (with-replacement fill hit a point
                # whose views are all taken). Draw a random unused view from
                # ANY point in the pool as a last resort. If everything is
                # exhausted, we bail.
                fallback_pool = []
                for q in chosen_points:
                    if q in unused_by_point and unused_by_point[q]:
                        fallback_pool.extend((q, v) for v in unused_by_point[q])
                if not fallback_pool:
                    return None
                q, pick = fallback_pool[int(rng.integers(0, len(fallback_pool)))]
                unused_by_point[q].remove(pick)
            else:
                j = int(rng.integers(0, len(avail)))
                pick = avail[j]
                avail.pop(j)
            local_view_ids.append(pick)

        return local_view_ids, False

    def _load_covis_graph(self, building_idx):
        """Lazy-load one RGB+surface covis sidecar in the current worker."""
        if self._covis_cache is None:
            self._covis_cache = {}
            self._covis_lru = []
        building = self.buildings[building_idx]
        cached = self._covis_cache.get(building)
        if cached is not None:
            self._covis_lru.remove(building)
            self._covis_lru.append(building)
            return cached

        path = osp.join(
            self.ROOT, self.covis_dirname, building + ".npz"
        )
        if not osp.isfile(path):
            return None
        try:
            graph = TaskonomyCovisGraph(path)
        except Exception as error:
            print(
                f"[Taskonomy_H5] covis load failed {path}: {error}",
                flush=True,
            )
            return None
        if graph.building != building:
            print(
                f"[Taskonomy_H5] covis building mismatch: "
                f"{path} contains {graph.building}",
                flush=True,
            )
            return None
        while len(self._covis_cache) >= self.covis_cache_size:
            old = self._covis_lru.pop(0)
            self._covis_cache.pop(old, None)
        self._covis_cache[building] = graph
        self._covis_lru.append(building)
        return graph

    def _sample_covis(self, num_views, start_id, building_idx, rng):
        """Final Taskonomy balanced RGB+surface co-visibility sampler."""
        graph = self._load_covis_graph(building_idx)
        if graph is None:
            return None

        b_start = int(self.building_start[building_idx])
        anchor_local = int(start_id) - b_start
        anchor_position = None
        anchor_node = graph.source_to_node.get(anchor_local)
        if anchor_node is not None:
            anchor_position = int(graph.position_ids[anchor_node])
        else:
            # The offline graph keeps at most 16 representative orientations
            # per physical position. Map a non-representative dataloader anchor
            # to its nearest graph position by metric camera centre.
            building = self.buildings[building_idx]
            h5_path = osp.join(self.ROOT, building + ".h5")
            try:
                pose = self._get_h5(h5_path)["poses"][anchor_local]
                center = np.asarray(pose[:3, 3], dtype=np.float64)
                anchor_position = int(
                    np.argmin(
                        np.linalg.norm(
                            graph.position_centers - center[None],
                            axis=1,
                        )
                    )
                )
            except Exception:
                anchor_position = None

        diameter = (
            self.covis_small_max_diameter_m
            if num_views < self.covis_large_view_threshold
            else self.covis_large_max_diameter_m
        )
        # Prefer the batch/viewer anchor when it can fill the requested group.
        # If that local neighbourhood is too small, retry elsewhere in the same
        # building rather than weakening score/diameter constraints.
        sampled = sample_balanced_covis_adaptive(
            graph,
            num_views,
            rng,
            min_score=self.covis_min_score,
            fallback_min_score=self.covis_fallback_min_score,
            max_views_per_position=self.covis_max_views_per_position,
            adaptive_max_views_per_position=(
                self.covis_adaptive_max_views_per_position
            ),
            max_position_diameter_m=diameter,
            max_attempts=self.covis_anchor_attempts,
            anchor_position_id=anchor_position,
        )
        if sampled is None:
            sampled = sample_balanced_covis_adaptive(
                graph,
                num_views,
                rng,
                min_score=self.covis_min_score,
                fallback_min_score=self.covis_fallback_min_score,
                max_views_per_position=self.covis_max_views_per_position,
                adaptive_max_views_per_position=(
                    self.covis_adaptive_max_views_per_position
                ),
                max_position_diameter_m=diameter,
                max_attempts=self.covis_max_attempts,
                anchor_position_id=None,
            )
        if sampled is None:
            return None
        graph_nodes, stats = sampled
        local_view_ids = [
            int(graph.source_ids[node]) for node in graph_nodes
        ]
        return local_view_ids, False, stats

    def _fetch_views(self, idx, resolution, rng, num_views, attempts=0):
        # Phase 1: select views (mirror Taskonomy_Multi semantics)
        start_id = int(self.start_img_ids[idx % len(self.start_img_ids)])
        building_idx = int(self.sceneids[start_id])
        all_image_ids = self.scene_img_list[building_idx]

        image_idxs = None
        ordered_video = False

        modes = list(self.sample_probs)
        probabilities = np.asarray(
            [self.sample_probs[mode] for mode in modes],
            dtype=np.float64,
        )
        if probabilities.sum() <= 0:
            modes = ["covis"]
            probabilities = np.ones(1, dtype=np.float64)
        probabilities /= probabilities.sum()
        requested_mode = modes[
            int(rng.choice(len(modes), p=probabilities))
        ]
        actual_mode = requested_mode
        covis_stats = None

        if requested_mode == "covis":
            got = self._sample_covis(
                num_views, start_id, building_idx, rng
            )
            if got is not None:
                local_view_ids, ordered_video, covis_stats = got
                b_start = int(self.building_start[building_idx])
                image_idxs = (
                    np.asarray(local_view_ids, dtype=np.int64) + b_start
                )
            else:
                # Sidecar may still be building during a resumable full-corpus
                # run, or a tiny scene may lack enough capped graph capacity.
                # Preserve training continuity without silently weakening the
                # final covis constraints.
                actual_mode = "point_local_fallback"

        if image_idxs is None and requested_mode in (
            "point_local",
            "covis",
        ):
            got = self._sample_point_local(num_views, start_id, building_idx, rng)
            if got is not None:
                local_view_ids, ordered_video = got
                b_start = int(self.building_start[building_idx])
                image_idxs = np.asarray(local_view_ids, dtype=np.int64) + b_start
                if requested_mode == "point_local":
                    actual_mode = "point_local"

        if image_idxs is None:
            actual_mode = "temporal_fallback"
            pos, ordered_video = self.extract_view_sequence(
                num_views,
                start_id,
                all_image_ids.tolist(),
                rng,
                max_interval=self.max_interval,
                video_prob=self.video_prob,
                fix_interval_prob=self.fix_interval_prob,
                block_shuffle=self.resolve_block_shuffle(self.block_shuffle),
            )
            image_idxs = np.array(all_image_ids)[pos]

        building = self.buildings[building_idx]
        h5_path = osp.join(self.ROOT, building + ".h5")
        try:
            f = self._get_h5(h5_path)
            reader = FrameReader(f, normal_key="normal" if "normal" in f else "gt_normal")
            K_ds = f["intrinsics"]
            P_ds = f["poses"]
        except Exception:
            if attempts < 5:
                new_idx = int(rng.integers(0, len(self.start_img_ids)))
                return self._fetch_views(new_idx, resolution, rng, num_views,
                                         attempts + 1)
            return []

        views = []
        for view_global_id in image_idxs:
            local_idx = self._local_index(view_global_id, building_idx)
            point_id = self.view_point_ids[int(view_global_id)]
            view_id = self.view_view_ids[int(view_global_id)]

            try:
                rgb_image, depthmap, normal = reader.read(local_idx, normalize_float=True)
            except CorruptRGB:
                continue
            np.nan_to_num(depthmap, copy=False, posinf=0, neginf=0)
            depthmap[depthmap < 0] = 0

            intrinsics = K_ds[local_idx].astype(np.float32).copy()
            camera_pose = P_ds[local_idx].astype(np.float32).copy()

            try:
                rgb_image, depthmap, intrinsics, normal = self._apply_crop_and_resize(
                    rgb_image, depthmap, intrinsics, resolution, rng=rng,
                    info=f"{building}_p{point_id}_v{view_id}",
                    normalmap=normal,
                )
            except Exception:  # skip bad view (bad intrinsics/decode/shape); padded later
                continue

            if (depthmap > 0).sum() == 0 or not np.isfinite(camera_pose).all():
                continue

            views.append(dict(
                img=rgb_image,
                depthmap=depthmap.astype(np.float32),
                normals=normal,
                camera_poses=camera_pose.astype(np.float32),
                camera_intrs=intrinsics.astype(np.float32),
                dataset="taskonomy",
                label=f"{building}_p{point_id}_v{view_id}",
                instance=f"{h5_path}::point_{point_id}_view_{view_id}",
                is_metric=self.is_metric,
                is_video=ordered_video,
                sample_mode=actual_mode,
                nvs_sample=self.nvs_sample,
                scale_norm=True,
                cam_align=True,
            ))

        if len(views) < num_views:
            # Pad within THIS scene when we got at least one valid view; only
            # jump to a random (different) scene when the scene yielded nothing.
            # Retrying-random on a partial shortfall silently swapped in another
            # scene's data (cross-scene fallback bug).
            if views:
                while len(views) < num_views:
                    views.append(copy_view(views[int(rng.integers(0, len(views)))]))
            elif attempts < 5:
                new_idx = int(rng.integers(0, len(self.start_img_ids)))
                return self._fetch_views(new_idx, resolution, rng, num_views,
                                         attempts + 1)

        assert len(views) == num_views, (
            f"Expected {num_views} views, got {len(views)}"
        )
        return views

    def __del__(self):
        try:
            if getattr(self, "_h5_cache", None) is not None:
                self._h5_cache.close_all()
        except Exception:
            pass
