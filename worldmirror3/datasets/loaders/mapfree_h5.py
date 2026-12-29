"""MapFree H5 metadata, temporal and overlap sampling."""
import os.path as osp

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

from wm_common.data.storage.frames import read_frame
from worldmirror3.datasets.common.multiview_dataset import MultiViewDataset
from worldmirror3.datasets.common.io_utils import load_or_build_cache
from ._base.named_frames import NamedFrames
from wm_common.data.streaming_covis import (
    StreamingCovisGraphCache,
    record_covis_repeat,
    sample_streaming_frontier_resilient,
)


class MapFree_H5_Multi(NamedFrames, MultiViewDataset):

    _DEFAULT_VIDEO_PROB = 1.0

    def __init__(self, *args, ROOT, video=False, max_interval=30, nvs_sample=True, edge_mask_rtol=0.02,
                 video_prob=None, block_shuffle=None,
                 fix_interval_prob=None, sample_probs=None,
                 covis_dirname="covis_matrix", covis_min_score=0.2,
                 covis_score_power=2.0, covis_pad_repeat=True, **kwargs):
        self.sample_probs = dict(
            sample_probs or {"temporal": 0.8, "overlap": 0.2}
        )
        unknown = set(self.sample_probs) - {"temporal", "overlap"}
        if unknown:
            raise ValueError(
                f"MapFree sample_probs supports only temporal/overlap, "
                f"got unknown modes {sorted(unknown)}"
            )
        values = np.asarray(list(self.sample_probs.values()), dtype=np.float64)
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("MapFree sample_probs must be finite and non-negative")
        if values.sum() <= 0:
            raise ValueError("MapFree sample_probs must have positive sum")
        self.covis_dirname = str(covis_dirname)
        self.covis_min_score = float(covis_min_score)
        self.covis_score_power = float(covis_score_power)
        self.covis_pad_repeat = bool(covis_pad_repeat)
        self.ROOT = ROOT
        self.video = video
        self.is_metric = True
        self.max_interval = max_interval
        self.nvs_sample = nvs_sample
        self.edge_mask_rtol = float(edge_mask_rtol)
        super().__init__(*args, **kwargs)
        self._load_data()
        self.video_prob = video_prob if video_prob is not None else (1.0 if self.video else 0.9)
        self.block_shuffle = block_shuffle if block_shuffle is not None else 16
        self.fix_interval_prob = fix_interval_prob if fix_interval_prob is not None else (0.9 if self.video else 0.5)
        self._covis_graphs = None
        self._covis_repeat_samples = 0
        self._covis_repeat_views = 0

    def __len__(self):
        return len(self.scope)

    def get_image_num(self):
        return len(self.images)

    def get_stats(self):
        return f"{len(self)} groups of views"

    def _load_data(self):
        """Load metadata from the base (24-view) cache, then, only when the
        requested num_views exceeds the smallest group's frame count, drop the
        groups that are too small (mirrors the source's build-time
        `len(group) < num_views -> continue` filter, but done in-memory on the
        base cache instead of requiring a per-num_views cache file).

        Why override the source _load_data: the H5 root ships ONLY the base
        cache (cached_metadata_50_col_only.h5). The source picks a
        `..._{num_views}views.h5` name for num_views > 24 and, when it's absent,
        falls back to _build() — but _build scans the RAW MapFree file layout
        (metadata.pkl / rgb dirs), which does not exist in the H5-packed root.
        So we always read the base cache here and filter in memory.
        """
        cache_file = f"{self.ROOT}/cached_metadata_50_col_only.h5"

        def _load(path):
            with h5py.File(path, "r") as hf:
                self.scenes = list(map(lambda x: x.decode("utf-8"), hf["scenes"][:]))
                self.sceneids = hf["sceneids"][:]
                self.scope = hf["scope"][:]
                self.video_flags = hf["video_flags"][:]
                self.groups = hf["groups"][:]
                self.id_ranges = hf["id_ranges"][:]
                self.images = hf["images"][:]

        def _build():
            # No raw layout in the H5 root — the base cache must exist.
            raise FileNotFoundError(
                f"[MapFree_H5] base metadata cache not found: {cache_file}. "
                f"The H5 root only ships the base cache; rebuilding from raw "
                f"files is not supported here."
            )

        # No _save: we never write a per-num_views cache for the H5 variant.
        load_or_build_cache(cache_file, _load, _build, lambda p: None, name="MapFree_H5")

        # ---- in-memory filter: keep groups with >= num_views frames ----
        # group i occupies rows scope[i] : scope[i+1] of `groups`; its frame
        # count is that row span. The base cache was built with num_views<=24,
        # so glen.min() >= (cache build num_views); only filter when the
        # requested num_views is larger than the smallest available group.
        n_groups = len(self.scope)
        if n_groups == 0:
            return
        if float(self.sample_probs.get("overlap", 0.0)) > 0:
            # Overlap frontier uses the full scene sidecar and supports
            # connected repeat padding, so legacy group length is not a
            # validity constraint. Temporal redirects to overlap if too short.
            return
        ends = np.append(self.scope[1:], len(self.groups))
        glen = ends - self.scope  # frames per group
        if self.num_views <= int(glen.min()):
            # Every group already has enough frames — use the base cache as-is.
            return

        keep = glen >= self.num_views
        if keep.all():
            return
        if not keep.any():
            return

        # Rebuild the group-indexed arrays for the kept groups, recomputing the
        # `groups` row concatenation and the `scope` offsets so all per-group
        # indices stay consistent with _fetch_views.
        old_scope = self.scope
        kept_idx = np.nonzero(keep)[0]
        new_groups_parts = []
        new_scope = np.empty(len(kept_idx), dtype=old_scope.dtype)
        cursor = 0
        for new_i, gi in enumerate(kept_idx):
            s, e = int(old_scope[gi]), int(ends[gi])
            new_groups_parts.append(self.groups[s:e])
            new_scope[new_i] = cursor
            cursor += (e - s)

        self.groups = (
            np.concatenate(new_groups_parts, 0) if new_groups_parts
            else self.groups[:0]
        )
        self.scope = new_scope
        self.sceneids = self.sceneids[keep]
        self.video_flags = self.video_flags[keep]
        self.id_ranges = self.id_ranges[keep]
        # `images` / `scenes` are global pools (indexed by group contents), not
        # per-group, so they stay unchanged.

    def _fetch_views(self, idx, resolution, rng, num_views):
        scene = self.scenes[self.sceneids[idx]]
        modes = list(self.sample_probs)
        probs = np.asarray([self.sample_probs[m] for m in modes], np.float64)
        probs /= probs.sum()
        mode = "temporal" if self.video else modes[int(rng.choice(len(modes), p=probs))]
        if mode == "temporal":
            ids = np.arange(self.id_ranges[idx][0], self.id_ranges[idx][1])
            if len(ids) == 0:
                raise RuntimeError("[MapFree_H5] empty temporal candidate stream")
            cut_off = num_views if not self.allow_repeat else max(num_views // 3, 3)
            start_ids = ids[: len(ids) - cut_off + 1]
            start_id = rng.choice(start_ids) if len(start_ids) else ids[0]
            pos, ordered_video = self.extract_view_sequence(
                num_views, start_id, ids.tolist(), rng,
                max_interval=self.max_interval,
                video_prob=self.video_prob,
                fix_interval_prob=self.fix_interval_prob,
                block_shuffle=self.resolve_block_shuffle(self.block_shuffle),
            )
            ids = np.array(ids)[pos]
            image_idxs = self.images[ids]
        if mode == "overlap":
            ordered_video = False
            if self._covis_graphs is None:
                self._covis_graphs = StreamingCovisGraphCache(8)
            path = osp.join(self.ROOT, self.covis_dirname, scene + ".npz")
            if not osp.isfile(path):
                raise FileNotFoundError(
                    f"missing required MapFree covis sidecar: {path}"
                )
            graph = self._covis_graphs.get(path)
            if len(graph.node_ids) == 0:
                raise RuntimeError(f"MapFree covis sidecar has no nodes: {path}")
            group_start = int(self.scope[idx])
            anchor_pair = tuple(self.groups[group_start, :2].astype(np.int64))
            anchor_id = int(anchor_pair[0]) << 32 | int(anchor_pair[1])
            anchor_node = graph.node_index(anchor_id)
            chosen, n_unique = sample_streaming_frontier_resilient(
                graph, num_views, rng, anchor_node=anchor_node,
                min_score=self.covis_min_score,
                score_power=self.covis_score_power,
                allow_repeat=self.allow_repeat,
                pad_repeat=self.covis_pad_repeat,
                balanced_repeat=(
                    getattr(self, "_tiered_sampling_mode", None)
                    == "tier_floor_repeat"
                ),
                return_unique_count=True,
            )
            if chosen is None:
                if getattr(self, "_strict_no_repeat", False):
                    raise RuntimeError(
                        f"strict_n could not find {num_views} connected "
                        f"unique MapFree views in {path}"
                    )
                chosen = [int(anchor_node or 0)] * num_views
                n_unique = 1
            record_covis_repeat(self, num_views, n_unique)
            packed = graph.node_ids[np.asarray(chosen)]
            image_idxs = np.stack(
                [(packed >> 32), (packed & 0xFFFFFFFF)], axis=1
            ).astype(np.int64)

        views = []
        for v, view_idx in enumerate(image_idxs):
            seq_id, frame_id = int(view_idx[0]), int(view_idx[1])
            rel = f"{scene}/dense{seq_id}"
            fr = f"frame_{frame_id:05d}"
            img_path = osp.join(self.ROOT, scene, f"dense{seq_id}", "rgb", fr + ".jpg")

            f = self._get_h5(rel)
            li = self._frame_map(rel, f)[fr]
            image, depthmap, normal = read_frame(f, li)
            depthmap = np.nan_to_num(depthmap.astype(np.float32), nan=0, posinf=0, neginf=0)
            if not self.normal_enhancement:
                normal = None
            intrinsics = f["intrinsics"][li].astype(np.float32)
            camera_pose = f["poses"][li].astype(np.float32)

            image, depthmap, intrinsics, normal = self._apply_crop_and_resize(
                image, depthmap, intrinsics, resolution, rng, info=(img_path),
                normalmap=normal,
            )

            views.append(
                dict(
                    img=image,
                    depthmap=depthmap,
                    normals=normal,
                    camera_poses=camera_pose,
                    camera_intrs=intrinsics,
                    dataset="MapFree",
                    label=img_path,
                    is_metric=self.is_metric,
                    instance=img_path,
                    is_video=ordered_video,
                    nvs_sample=self.nvs_sample,
                    scale_norm=True,
                    cam_align=True,
                )
            )
        assert len(views) == num_views
        return views
