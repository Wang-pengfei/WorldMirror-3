"""ScanNetpp H5 metadata, temporal and overlap sampling."""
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


class ScanNetpp_H5_Multi(NamedFrames, MultiViewDataset):

    _DEFAULT_VIDEO_PROB = 1.0

    def __init__(self, *args, ROOT, video=False, max_interval=3, nvs_sample=True,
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
                f"ScanNet++ sample_probs supports only temporal/overlap, "
                f"got unknown modes {sorted(unknown)}"
            )
        values = np.asarray(list(self.sample_probs.values()), dtype=np.float64)
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("ScanNet++ sample_probs must be finite and non-negative")
        if values.sum() <= 0:
            raise ValueError("ScanNet++ sample_probs must have positive sum")
        self.covis_dirname = str(covis_dirname)
        self.covis_min_score = float(covis_min_score)
        self.covis_score_power = float(covis_score_power)
        self.covis_pad_repeat = bool(covis_pad_repeat)
        self.ROOT = ROOT
        self.video = video
        self.is_metric = True
        self.max_interval = max_interval
        self.nvs_sample = nvs_sample
        super().__init__(*args, **kwargs)
        self.depth_enhancement = False
        self.loaded_data = self._load_data()
        self.video_prob = video_prob if video_prob is not None else (1.0 if self.video else 0.9)
        self.block_shuffle = block_shuffle if block_shuffle is not None else 16
        self.fix_interval_prob = fix_interval_prob if fix_interval_prob is not None else (0.9 if self.video else 0.5)
        self._covis_graphs = None
        self._covis_repeat_samples = 0
        self._covis_repeat_views = 0

    def __len__(self):
        return len(self.groups) * 10

    def get_image_num(self):
        return self.image_num

    def _load_data(self):
        """Load metadata from the base ScanNet++ cache, then drop groups with
        fewer than num_views frames — but only when num_views exceeds the
        smallest group in the base cache (otherwise use it as-is).

        Why override: the H5 root ships ONLY the base cache
        (cached_metadata_scannetpp{suffix}{skip}.h5). The source picks a
        `..._{num_views}views...` name for num_views > 24 and, when absent,
        falls back to _build() which scans raw `all_metadata.npz` /
        new_scene_metadata.npz — not present in the H5-packed root. So we always
        read the base cache and filter the per-group lists in memory.
        """
        _sk = self._skip_cache_tag()
        suffix = "_dslr" if self.video else ""
        cache_file = osp.join(self.ROOT, f"cached_metadata_scannetpp{suffix}{_sk}.h5")

        def _load(path):
            with h5py.File(path, "r") as hf:
                self.scenes = [s.decode("utf-8") for s in hf["scenes"][:]]
                self.sceneids = hf["sceneids"][:].astype(np.int64)
                self.images = [s.decode("utf-8") for s in hf["images"][:]]
                self.intrinsics = hf["intrinsics"][:].astype(np.float32)
                self.trajectories = hf["trajectories"][:].astype(np.float32)
                self.groups = [np.array(x, dtype=np.int64) for x in hf["groups"]]
                self.id_ranges = [np.array(x, dtype=np.int64) for x in hf["id_ranges"]]
                self.image_num = int(hf["image_num"][()])

        def _build():
            raise FileNotFoundError(
                f"[ScanNetpp_H5] base metadata cache not found: {cache_file}. "
                f"The H5 root only ships the base cache; rebuilding from raw "
                f"metadata is not supported here."
            )

        load_or_build_cache(cache_file, _load, _build, lambda p: None, name="ScanNetpp_H5")

        # ---- in-memory filter: keep groups with >= num_views frames ----
        # groups[i] already contains the ref frame (source _build inserts it),
        # so its length is the full candidate count. The base cache was built
        # with num_views<=24, so glen.min() >= that; only filter when the
        # requested num_views is larger than the smallest available group.
        if not self.groups:
            return
        if float(self.sample_probs.get("overlap", 0.0)) > 0:
            # Frontier uses the complete scene graph; do not discard valid
            # anchors merely because the legacy reference group is shorter
            # than a dynamic high-view request.
            return
        glen = np.array([len(g) for g in self.groups])
        if self.num_views <= int(glen.min()):
            return  # every group already large enough — use base cache as-is

        keep = glen >= self.num_views
        if keep.all():
            return
        if not keep.any():
            # High-view training may still use overlap-frontier with connected
            # repeat padding. Keep all groups; the temporal branch redirects to
            # overlap when its candidate stream is too short.
            return
        # groups / id_ranges are parallel per-group lists; scenes / sceneids /
        # images / intrinsics / trajectories are global (indexed by the ids
        # stored inside groups), so only the two per-group lists are filtered.
        self.groups = [g for g, k in zip(self.groups, keep) if k]
        self.id_ranges = [r for r, k in zip(self.id_ranges, keep) if k]

    def _fetch_views(self, idx, resolution, rng, num_views):
        idx = idx // 10
        image_idxs = self.groups[idx]

        image_idxs_video = self.id_ranges[idx]
        # dslr_only: the base builder cross-maps a DSLR ref to iPhone ids, but
        # there are no iPhone frames -> id_ranges is empty and the ordered/video
        # branch below is never usable (falls to the shuffled else-branch). The
        # group itself IS the scene's DSLR frames in sorted frame order, so use
        # it as the ordered candidate pool when id_ranges is empty.
        if len(image_idxs_video) == 0:
            image_idxs_video = np.asarray(self.groups[idx], dtype=np.int64)
        cut_off = num_views if not self.allow_repeat else max(num_views // 3, 3)
        start_image_idxs = image_idxs_video[: len(image_idxs_video) - cut_off + 1]

        modes = list(self.sample_probs)
        probs = np.asarray([self.sample_probs[m] for m in modes], np.float64)
        probs /= probs.sum()
        mode = "temporal" if self.video else modes[int(rng.choice(len(modes), p=probs))]
        if mode == "temporal":
            if len(image_idxs_video) == 0:
                raise RuntimeError(
                    "[ScanNetpp_H5] empty temporal candidate stream"
                )
            start_id = (
                rng.choice(start_image_idxs)
                if len(start_image_idxs) else image_idxs_video[0]
            )
            pos, ordered_video = self.extract_view_sequence(
                num_views, start_id, image_idxs_video.tolist(), rng,
                max_interval=self.max_interval,
                video_prob=self.video_prob,
                fix_interval_prob=self.fix_interval_prob,
                block_shuffle=self.resolve_block_shuffle(self.block_shuffle),
            )
            image_idxs = np.array(image_idxs_video)[pos]
        else:
            mode = "overlap"
            ordered_video = False
            if self._covis_graphs is None:
                self._covis_graphs = StreamingCovisGraphCache(16)
            scene_id = int(self.sceneids[int(image_idxs[0])])
            scene = self.scenes[scene_id]
            sidecar = osp.join(
                self.ROOT, self.covis_dirname, scene + ".npz"
            )
            if not osp.isfile(sidecar):
                raise FileNotFoundError(
                    f"missing required ScanNet++ covis sidecar: {sidecar}"
                )
            graph = self._covis_graphs.get(sidecar)
            if len(graph.node_ids) == 0:
                raise RuntimeError(
                    f"ScanNet++ covis sidecar has no nodes: {sidecar}"
                )
            # The original group is reference-centred but the legacy cache
            # discarded the explicit reference. Pick a member as the requested
            # anchor; the frontier sampler retries other scene anchors if its
            # component cannot fill the sample.
            requested = int(image_idxs[0])
            chosen, n_unique = sample_streaming_frontier_resilient(
                graph, num_views, rng,
                anchor_node=graph.node_index(requested),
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
                        f"unique ScanNet++ views in {sidecar}"
                    )
                fallback_node = graph.node_index(requested)
                if fallback_node is None:
                    fallback_node = 0
                chosen = [int(fallback_node)] * num_views
                n_unique = 1
            record_covis_repeat(self, num_views, n_unique)
            image_idxs = graph.node_ids[np.asarray(chosen)]

        views = []
        for v, view_idx in enumerate(image_idxs):
            scene_id = self.sceneids[view_idx]
            scene = self.scenes[scene_id]
            scene_dir = osp.join(self.ROOT, scene)

            intrinsics = self.intrinsics[view_idx]
            camera_pose = self.trajectories[view_idx]
            basename = self.images[view_idx]

            f = self._get_h5(scene)
            li = self._frame_map(scene, f)[basename]
            rgb_image, depthmap, normal = read_frame(f, li)
            depthmap = depthmap.astype(np.float32)
            depthmap = np.nan_to_num(depthmap, nan=0, posinf=0, neginf=0)
            if not self.normal_enhancement:
                normal = None

            rgb_image, depthmap, intrinsics, normal = self._apply_crop_and_resize(
                rgb_image, depthmap, intrinsics, resolution, rng=rng, info=view_idx,
                normalmap=normal,
            )

            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap.astype(np.float32),
                    normals=normal,
                    camera_poses=camera_pose.astype(np.float32),
                    camera_intrs=intrinsics.astype(np.float32),
                    dataset="ScanNet++",
                    label=scene + "_" + basename,
                    instance=osp.join(scene_dir, "images", basename + ".jpg"),
                    is_metric=self.is_metric,
                    is_video=ordered_video,
                    nvs_sample=self.nvs_sample,
                    scale_norm=True,
                    cam_align=True,
                )
            )
        assert len(views) == num_views
        return views
