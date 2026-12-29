"""H5-backed MegaDepth-X multi-view loader.

Layout expected (one H5 per scene/component)::

    {ROOT}/<scene>/<component>.h5
        attrs:
            dataset_name="megadepth_x", format_version=...,
            scene=<str>, component=<str>, num_frames=N,
            rgb_jpeg_quality=int,
            is_metric=False, edge_filter_applied=False,
            sky_sentinel="none", depth_unit=..., invalid_sentinel="zero",
            depth_density="dense", variable_resolution=True,
            long_side_cap=2048, resize_per_frame=True
        datasets:
            image_names         str[N]
            rgb                 vlen[uint8]    JPEG bytes
            depth_clean_flat    vlen[float16]  flattened depth (reshape via depth_shape)
            depth_shape         i32[N,2]
            rgb_shape           i32[N,2]
            rgb_shape_orig      i32[N,2]
            depth_shape_orig    i32[N,2]
            resize_scale_rgb    f32[N]
            resize_scale_depth  f32[N]
            intrinsics          f32[N,3,3]
            poses               f32[N,4,4]     c2w (OpenCV)

Camera convention: OpenCV c2w (already converted at pack time).
Depth: dense, non-metric (relative SfM scale), invalid_sentinel = 0.

Indexing strategy
-----------------
Each ``(scene, component)`` pair is treated as ONE indexable scene -- this
matches the H5 file granularity exactly and avoids cross-component sampling
(which the original loader was already prone to skip because cross-component
frames have different intrinsics/coordinate systems). Runtime selection uses
the component's precomputed streaming-covis sidecar.
"""
import os
import os.path as osp
import time

import h5py
import hdf5plugin  # noqa: F401  (registers Blosc2)
import numpy as np

from worldmirror3.datasets.common.multiview_dataset import MultiViewDataset
from worldmirror3.datasets.common.io_utils import load_or_build_cache
from worldmirror3.datasets.common.h5.views import copy_view
from wm_common.data.storage.frames import FrameReader
from worldmirror3.datasets.common.h5.streaming_covis_mixin import H5StreamingCovisMixin


# -----------------------------------------------------------------------------
from wm_common.data.storage.handles import H5FileCache


class MegaDepthX_H5_Multi(H5StreamingCovisMixin, MultiViewDataset):
    """H5-backed MegaDepth-X loader.  Drop-in replacement for MegaDepthX_Multi.

    Each indexable "scene" corresponds to one ``<scene>/<component>.h5``
    file.  Within a scene, frame indices are 0..N-1 and the sampling logic
    mirrors :class:`MegaDepthX_Multi`.

    Args:
        ROOT: H5 root.
        max_interval, video, nvs_sample: same semantics as MegaDepthX_Multi.
    """
    CACHE_VERSION = 2
    MIN_COVIS_SCENE_VIEWS = 8

    def __init__(self, *args, ROOT, video=False, max_interval=20,
                 nvs_sample=True, scan_workers=32, video_prob=None,
                 block_shuffle=None, fix_interval_prob=None,
                 covis_dirname="covis_matrix", covis_min_score=0.1,
                 covis_score_power=2.0, covis_pad_repeat=True, **kwargs):
        self.ROOT = ROOT
        self.video = video
        self.max_interval = max_interval
        self.is_metric = False
        self.nvs_sample = nvs_sample
        self.scan_workers = scan_workers
        super().__init__(*args, **kwargs)
        # video_prob/block_shuffle/fix_interval_prob/max_interval are accepted
        # only for backward-compatible configs. This unordered dataset is now
        # sampled exclusively from its offline covis graph.
        self._init_streaming_covis(
            covis_dirname=covis_dirname,
            covis_min_score=covis_min_score,
            covis_score_power=covis_score_power,
            covis_pad_repeat=covis_pad_repeat,
        )

        self._load_data()
        self._h5_cache = None  # lazy init per worker

    # ─── Metadata cache ──────────────────────────────────────────────────────
    def _cache_path(self):
        return osp.join(
            self.ROOT,
            f"cached_metadata_megadepthx_h5_v{self.CACHE_VERSION}_"
            f"{self.num_views}views.h5",
        )

    def _load_data(self):
        cache_file = self._cache_path()

        def _load(path):
            t0 = time.time()
            self._load_cache(path)
            print(f"[MegaDepthX_H5] Cache loaded: "
                  f"{len(self.scenes)} scenes, "
                  f"{self._total_views} views in "
                  f"{time.time()-t0:.1f}s")

        load_or_build_cache(cache_file, _load, self._build_metadata,
                            self._write_cache, name="MegaDepthX_H5")

    def _load_cache(self, cache_file):
        with h5py.File(cache_file, "r", locking=False) as hf:
            self.scenes = [
                s.decode("utf-8") if isinstance(s, bytes) else str(s)
                for s in hf["scenes"][:]
            ]
            self.h5_paths = [
                s.decode("utf-8") if isinstance(s, bytes) else str(s)
                for s in hf["h5_paths"][:]
            ]
            self.num_frames_list = hf["num_frames_list"][:].astype(np.int64).tolist()
            self.sceneids = hf["sceneids"][:].astype(np.int64)
            self.start_img_ids = hf["start_img_ids"][:].astype(np.int64)
            self.scene_img_list = [
                np.array(x, dtype=np.int64) for x in hf["scene_img_list"]
            ]
        self._total_views = int(self.sceneids.shape[0])

    def _build_metadata(self):
        """Walk ROOT/<scene>/<component>.h5 and collect num_frames per file."""
        t0 = time.time()
        # Covis frontier supports connected repeat padding, so short components
        # remain usable when dynamic training requests 256/320 views.
        cut_off = self.MIN_COVIS_SCENE_VIEWS

        scene_entries = []  # (scene_label, h5_relpath, num_frames)
        for scene in sorted(os.listdir(self.ROOT)):
            scene_dir = osp.join(self.ROOT, scene)
            if not osp.isdir(scene_dir):
                continue
            for fname in sorted(os.listdir(scene_dir)):
                if not fname.endswith(".h5"):
                    continue
                comp = fname[:-3]
                h5_path = osp.join(scene_dir, fname)
                try:
                    with h5py.File(h5_path, "r", locking=False) as f:
                        n = int(f.attrs.get("num_frames",
                                            f["intrinsics"].shape[0]))
                except Exception as e:
                    print(f"[MegaDepthX_H5] skip {h5_path}: {e}")
                    continue
                if n < cut_off:
                    continue
                scene_label = f"{scene}/{comp}"
                rel_path = osp.relpath(h5_path, self.ROOT)
                scene_entries.append((scene_label, rel_path, n))

        scenes = []
        h5_paths = []
        num_frames_list = []
        sceneids = []
        scene_img_list = []
        start_img_ids = []
        offset = 0
        for j, (label, rel, n) in enumerate(scene_entries):
            scenes.append(label)
            h5_paths.append(rel)
            num_frames_list.append(int(n))
            ids = list(range(offset, offset + n))
            scene_img_list.append(np.array(ids, dtype=np.int64))
            sceneids.extend([j] * n)
            start_img_ids.extend(ids[: n - cut_off + 1])
            offset += n

        self.scenes = scenes
        self.h5_paths = h5_paths
        self.num_frames_list = num_frames_list
        self.sceneids = np.array(sceneids, dtype=np.int64)
        self.scene_img_list = scene_img_list
        self.start_img_ids = np.array(start_img_ids, dtype=np.int64)
        self._total_views = int(self.sceneids.shape[0])

        print(f"[MegaDepthX_H5] Built metadata: {len(scenes)} scenes, "
              f"{self._total_views} views in {time.time()-t0:.1f}s")

    def _write_cache(self, tmp):
        vlen_i64 = h5py.vlen_dtype(np.dtype("int64"))
        with h5py.File(tmp, "w", locking=False) as hf:
            hf.create_dataset(
                "scenes",
                data=np.array(self.scenes, dtype=object),
                dtype=h5py.string_dtype(encoding="utf-8"),
                compression="lzf", chunks=True,
            )
            hf.create_dataset(
                "h5_paths",
                data=np.array(self.h5_paths, dtype=object),
                dtype=h5py.string_dtype(encoding="utf-8"),
                compression="lzf", chunks=True,
            )
            hf.create_dataset(
                "num_frames_list",
                data=np.array(self.num_frames_list, dtype=np.int64),
                compression="lzf", chunks=True,
            )
            hf.create_dataset(
                "sceneids", data=self.sceneids,
                compression="lzf", chunks=True,
            )
            hf.create_dataset(
                "start_img_ids", data=self.start_img_ids,
                compression="lzf", chunks=True,
            )
            ds = hf.create_dataset(
                "scene_img_list", (len(self.scene_img_list),),
                dtype=vlen_i64,
            )
            for i, arr in enumerate(self.scene_img_list):
                ds[i] = arr

    # ─── Dataset interface ───────────────────────────────────────────────────
    def __len__(self):
        return len(self.start_img_ids)

    def get_image_num(self):
        return self._total_views

    # ─── Runtime helpers ─────────────────────────────────────────────────────
    def _get_h5(self, path):
        if self._h5_cache is None:
            self._h5_cache = H5FileCache(max_open=8, libver="latest", swmr=False)
        return self._h5_cache.get(path)

    def _local_index(self, view_global_id, scene_id):
        first_global = int(self.scene_img_list[scene_id][0])
        return int(view_global_id) - first_global

    # ─── View fetching ───────────────────────────────────────────────────────
    def _fetch_views(self, idx, resolution, rng, num_views, attempts=0):
        start_id = int(self.start_img_ids[idx % len(self.start_img_ids)])
        scene_idx = int(self.sceneids[start_id])
        all_image_ids = self.scene_img_list[scene_idx]

        if len(all_image_ids) == 0:
            if attempts < 5:
                new_idx = int(rng.integers(0, len(self.start_img_ids)))
                return self._fetch_views(new_idx, resolution, rng, num_views,
                                         attempts + 1)
            return []

        scene_label = self.scenes[scene_idx]
        h5_rel = self.h5_paths[scene_idx]
        h5_path = osp.join(self.ROOT, h5_rel)
        local_ids = self._sample_h5_streaming_covis(
            h5_rel, num_views, rng,
            anchor_local=self._local_index(start_id, scene_idx),
        )
        image_idxs = (
            np.asarray(local_ids, dtype=np.int64)
            + int(all_image_ids[0])
        )
        try:
            f = self._get_h5(h5_path)
            reader = FrameReader(f, normals=getattr(self, "normal_enhancement", False))
            K_ds = f["intrinsics"]
            P_ds = f["poses"]
            image_names_ds = f["image_names"] if "image_names" in f else None
        except Exception:
            if attempts < 5:
                new_idx = int(rng.integers(0, len(self.start_img_ids)))
                return self._fetch_views(new_idx, resolution, rng, num_views,
                                         attempts + 1)
            return []

        views = []
        for view_global_id in image_idxs:
            local_idx = self._local_index(view_global_id, scene_idx)

            try:
                rgb_image, depthmap, normal_in = reader.read(local_idx)
            except (ValueError, OSError):
                continue

            intrinsics = K_ds[local_idx].astype(np.float32).copy()
            camera_pose = P_ds[local_idx].astype(np.float32).copy()

            # ── Crop & resize (derives normals from depth when normal_in is None) ─
            try:
                rgb_image, depthmap, intrinsics, normalmap = (
                    self._apply_crop_and_resize(
                        rgb_image, depthmap, intrinsics, resolution,
                        rng=rng, info=int(view_global_id), normalmap=normal_in,
                    )
                )
            except Exception:  # skip bad view (bad intrinsics/decode/shape); padded later
                continue

            num_valid = (depthmap > 0.0).sum()
            if num_valid == 0 or not np.isfinite(camera_pose).all():
                continue

            # Reconstruct image filename for instance/label
            if image_names_ds is not None:
                try:
                    raw_name = image_names_ds[local_idx]
                    img_name = (raw_name.decode("utf-8")
                                if isinstance(raw_name, bytes)
                                else str(raw_name))
                except Exception:
                    img_name = f"frame_{local_idx:06d}"
            else:
                img_name = f"frame_{local_idx:06d}"

            views.append(dict(
                img=rgb_image,
                depthmap=depthmap.astype(np.float32),
                normals=(np.asarray(normalmap, dtype=np.float32)
                         if normalmap is not None else None),
                camera_poses=camera_pose,
                camera_intrs=intrinsics,
                dataset="megadepth_x",
                label=scene_label,
                instance=f"{h5_path}::{img_name}",
                is_metric=self.is_metric,
                is_video=False,
                nvs_sample=self.nvs_sample,
                scale_norm=True,
                cam_align=True,
            ))

        if len(views) < num_views:
            # Some frames in THIS scene were dropped (zero-depth / bad intrinsics).
            # As long as we got at least one valid view, pad from the views we
            # already have -- staying in the requested scene. Only jump to a
            # random scene when the scene yielded NOTHING (handled below). The
            # old code retried a random index whenever a single frame was
            # dropped, silently swapping in a DIFFERENT scene's data.
            if views:
                while len(views) < num_views:
                    views.append(copy_view(views[int(rng.integers(0, len(views)))]))
            elif attempts < 5:
                new_idx = int(rng.integers(0, len(self.start_img_ids)))
                return self._fetch_views(new_idx, resolution, rng, num_views,
                                         attempts + 1)

        if not views:
            if attempts < 10:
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
