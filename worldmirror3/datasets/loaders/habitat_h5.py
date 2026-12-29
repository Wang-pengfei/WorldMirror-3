"""H5-backed Habitat multi-view loader (co-visibility / overlap-graph sampling).

Reads ``python -m wm_common.datasets multiview habitat`` packs
with an optional co-visibility overlap graph.

WHY THIS DIFFERS FROM THE OLD HABITAT LOADER
--------------------------------------------
Habitat renders a scene as ~200 short "sequences" of ~5 frames each, but ALL
sequences of a scene share ONE world coordinate frame -- they are just 1000
views of the same room. The old loader locked each sample to a single 5-frame
sequence, so a 24/48-view request drew from only 5 frames -> ~80-90% duplicate
frames (effectively 3-4 unique cameras per sample).

FIX: treat every scene as ONE pool of all its frames and sample views by
co-visibility overlap, exactly like MP3D (frustum-overlap graph). Each H5 now
carries an ``overlap`` dataset [M,3] (rows (i, j, score), local frame indices)
computed offline. This loader is therefore a structural twin of ``mp3d_h5`` --
it exposes ``images`` / ``scene_img_list`` / ``overlaps`` so the Universal viewer
routes it through the same (MP3D) path.

Schema consumed: h5_common standard (rgb / depth / intrinsics / poses /
frame_names / normal) + ``overlap``. depth = metres, is_metric=True,
dataset="habitat". Falls back to a single-sequence scan (legacy behaviour) for
any H5 that has NOT been grafted with ``overlap`` yet.
"""
import os
import os.path as osp
import pickle

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
from wm_common.data.storage.frames import FrameReader
from collections import OrderedDict

from worldmirror3.datasets.common.io_utils import save_metadata_pickle
from worldmirror3.datasets.common.multiview_dataset import MultiViewDataset
from wm_common.data.storage.handles import H5FileCache
from wm_common.data.streaming_covis import (
    StreamingCovisGraph,
    record_covis_repeat,
    sample_streaming_frontier_resilient,
)


class Habitat_H5_Multi(MultiViewDataset):
    """H5-backed Habitat with co-visibility overlap sampling (MP3D-style)."""

    CACHE_VERSION = 2  # v2 = overlap-graph pool (v1 was single-sequence)

    def __init__(self, *args, ROOT, video=False, num_seq=200, num_frames=5,
                 num_scenes=-1, nvs_sample=True, overlap_min_score=0.2,
                 overlap_score_power=2.0, covis_pad_repeat=True, **kwargs):
        self.ROOT = ROOT
        self.video = video
        # num_seq/num_frames kept only for backward-compat kwargs; NO LONGER used
        # for routing/sampling (the whole scene is one overlap pool now).
        self.num_seq = num_seq
        self.num_frames = num_frames
        self.num_scenes = num_scenes
        self.nvs_sample = nvs_sample
        self.is_metric = True   # Habitat-Sim depth is metres
        self.overlap_min_score = float(overlap_min_score)
        self.overlap_score_power = float(overlap_score_power)
        self.covis_pad_repeat = bool(covis_pad_repeat)
        super().__init__(*args, **kwargs)
        self._load_data()
        self._h5_cache = None
        self._overlap_graphs = OrderedDict()
        # Habitat scenes average ~4e5 edges but the tail is much heavier, so the
        # cache is bounded by resident edges (8 B each) as well as by scene
        # count -- 64 average scenes is ~250 MB per dataloader worker.
        self._overlap_graph_cache_size = 64
        self._overlap_graph_edge_budget = int(
            os.environ.get("HABITAT_COVIS_EDGE_BUDGET", 32_000_000)
        )
        self._overlap_graph_edges = 0
        self._covis_repeat_samples = 0
        self._covis_repeat_views = 0

    # ---- metadata (mirrors mp3d_h5) ----------------------------------------
    def _cache_path(self):
        nv = "" if self.num_views <= 24 else f"_{self.num_views}views"
        return osp.join(self.ROOT, f"cached_metadata_habitat_h5_v{self.CACHE_VERSION}{nv}.pkl")

    def _scan_scenes(self):
        """Sorted scene rel-paths (no .h5). scene_rel = '{dataset}/{scene}'."""
        out = []
        for dp, _, files in os.walk(self.ROOT):
            for fn in sorted(files):
                if fn.endswith(".h5") and not fn.startswith("cached_metadata_"):
                    rel = osp.relpath(osp.join(dp, fn), self.ROOT)[:-3]
                    out.append(rel)
        return sorted(out)

    def _load_data(self):
        cache_file = self._cache_path()
        if osp.exists(cache_file):
            print(f"[Habitat_H5] Loading cached metadata from {cache_file}")
            try:
                with open(cache_file, "rb") as fh:
                    d = pickle.load(fh)
                self.scenes = d["scenes"]
                self.scene_datasets = d["scene_datasets"]
                self.scene_names = d["scene_names"]
                self.scene_img_list = d["scene_img_list"]
                self.images = d["images"]
                self.overlaps = d["overlaps"]
                self.frame_names = d["frame_names"]
                return
            except Exception as e:
                print(f"[Habitat_H5] cache load failed ({e}); rebuilding")

        scenes_all = self._scan_scenes()
        if self.num_scenes and self.num_scenes > 0:
            scenes_all = scenes_all[: self.num_scenes]

        offset = 0
        scenes, scene_datasets, scene_names = [], [], []
        scene_img_list, images, overlaps, frame_names = {}, [], {}, {}
        for scene_rel in scenes_all:
            h5p = osp.join(self.ROOT, scene_rel + ".h5")
            try:
                with h5py.File(h5p, "r", locking=False) as f:
                    names = [x.decode("utf-8") if isinstance(x, bytes) else str(x)
                             for x in f["frame_names"][:]]
                    if "overlap" in f:
                        overlap = f["overlap"][:].astype(np.float32)
                    else:
                        # not yet grafted -> synthesize within-sequence edges so
                        # the scene is still usable (legacy behaviour).
                        overlap = self._legacy_overlap_from_names(names)
            except Exception as e:
                print(f"[Habitat_H5] skip {h5p}: {e}")
                continue
            n_img = len(names)
            if n_img < 1 or len(overlap) == 0:
                continue
            ds_name = osp.dirname(scene_rel)
            sc_name = osp.basename(scene_rel)
            images.extend([(scene_rel, i, names[i]) for i in range(n_img)])
            scene_img_list[scene_rel] = np.arange(n_img, dtype=np.int64) + offset
            overlaps[scene_rel] = overlap
            frame_names[scene_rel] = names
            offset += n_img
            scenes.append(scene_rel)
            scene_datasets.append(ds_name)
            scene_names.append(sc_name)

        self.scenes = scenes
        self.scene_datasets = scene_datasets
        self.scene_names = scene_names
        self.scene_img_list = scene_img_list
        self.images = images
        self.overlaps = overlaps
        self.frame_names = frame_names
        save_metadata_pickle(cache_file, dict(
            scenes=scenes, scene_datasets=scene_datasets,
            scene_names=scene_names, scene_img_list=scene_img_list,
            images=images, overlaps=overlaps,
            frame_names=frame_names,
        ))

    @staticmethod
    def _legacy_overlap_from_names(names):
        """Fallback overlap for un-grafted H5: fully-connect frames within the
        same sequence (seq id = name.split('_')[0]) with score 0.5. Reproduces
        the old within-sequence sampling. Rows (i, j, 0.5), both directions."""
        from collections import defaultdict
        groups = defaultdict(list)
        for i, n in enumerate(names):
            groups[n.rsplit("_", 1)[0]].append(i)
        edges = []
        for g in groups.values():
            for a in range(len(g)):
                for b in range(len(g)):
                    if a != b:
                        edges.append((g[a], g[b], 0.5))
        return np.asarray(edges, dtype=np.float32) if edges else np.empty((0, 3), np.float32)

    def __len__(self):
        return len(self.images)

    def get_image_num(self):
        return len(self.images)

    def _get_h5(self, scene):
        if self._h5_cache is None:
            self._h5_cache = H5FileCache(max_open=8, libver="latest", swmr=False)
        return self._h5_cache.get(osp.join(self.ROOT, scene + ".h5"))

    # ---- overlap-graph sampling (ported verbatim from mp3d_h5) --------------
    def _fetch_views(self, idx, resolution, rng, num_views, attempts=0):
        scene, img_idx, _ = self.images[idx]
        graph = self._overlap_graphs.pop(scene, None)
        if graph is None:
            overlap = self.overlaps[scene]
            n = len(self.scene_img_list[scene])
            graph = StreamingCovisGraph.from_directed_edges(
                np.arange(n, dtype=np.int64),
                overlap[:, 0].astype(np.int64),
                overlap[:, 1].astype(np.int64),
                overlap[:, 2],
            )
        else:
            self._overlap_graph_edges -= int(len(graph.indices))
        self._overlap_graphs[scene] = graph
        self._overlap_graph_edges += int(len(graph.indices))
        while len(self._overlap_graphs) > 1 and (
            len(self._overlap_graphs) > self._overlap_graph_cache_size
            or self._overlap_graph_edges > self._overlap_graph_edge_budget
        ):
            _, evicted = self._overlap_graphs.popitem(last=False)
            self._overlap_graph_edges -= int(len(evicted.indices))
        chosen, n_unique = sample_streaming_frontier_resilient(
            graph, num_views, rng,
            anchor_node=graph.node_index(int(img_idx)),
            min_score=self.overlap_min_score,
            score_power=self.overlap_score_power,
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
                    f"strict_n could not find {num_views} connected unique "
                    f"Habitat views for image index {img_idx}"
                )
            chosen = [int(img_idx)] * num_views
            n_unique = 1
        record_covis_repeat(self, num_views, n_unique)
        local_ids = graph.node_ids[np.asarray(chosen)]
        image_idxs = self.scene_img_list[scene][local_ids]
        ordered_video = False

        use_moge = bool(getattr(self, "normal_enhancement", False))
        views = []
        for view_idx in image_idxs:
            scene, local_idx, basename = self.images[view_idx]
            ds_name = osp.dirname(scene)
            sc_name = osp.basename(scene)
            f = self._get_h5(scene)

            rgb_image, depthmap, normal = FrameReader(f, normals=use_moge).read(local_idx)
            intrinsics = f["intrinsics"][local_idx].astype(np.float32)
            camera_pose = f["poses"][local_idx].astype(np.float32)

            rgb_image, depthmap, intrinsics, normal = self._apply_crop_and_resize(
                rgb_image, depthmap, intrinsics, resolution, rng=rng,
                info=f"{scene}/{basename}", normalmap=normal,
            )

            num_valid = (depthmap > 0.0).sum()
            if num_valid == 0 or (not np.isfinite(camera_pose).all()):
                if attempts >= 5:
                    raise RuntimeError(f"No usable views in {type(self).__name__} at index {idx}")
                return self._fetch_views(idx, resolution, rng, num_views, attempts + 1)

            views.append(dict(
                img=rgb_image,
                depthmap=depthmap.astype(np.float32),
                normals=normal,
                camera_poses=camera_pose.astype(np.float32),
                camera_intrs=intrinsics.astype(np.float32),
                dataset="habitat",
                label=osp.join(ds_name, sc_name, basename),
                instance=osp.join(self.ROOT, ds_name, sc_name, basename + ".jpeg"),
                is_metric=self.is_metric,
                is_video=ordered_video,
                nvs_sample=self.nvs_sample,
                scale_norm=True,
                cam_align=True,
            ))
        assert len(views) == num_views
        return views

    def __del__(self):
        try:
            if getattr(self, "_h5_cache", None) is not None:
                self._h5_cache.close_all()
        except Exception:
            pass
