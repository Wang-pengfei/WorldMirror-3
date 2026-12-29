"""H5-backed Mill19 multi-view loader.

Layout expected (one H5 per scene)::

    {ROOT}/<scene_name>.h5         # building-pixsfm.h5 / rubble-pixsfm.h5
        attrs:
            dataset_name="mill19", format_version=...,
            scene_name=<str>, num_frames=N,
            height_rgb, width_rgb, height_depth, width_depth,
            rgb_jpeg_quality=int,
            has_depth=bool,
            is_metric=False,
            edge_filter_applied=False,
            sky_sentinel="none",
            depth_unit="relative",          # COLMAP scale, arbitrary
            invalid_sentinel="zero",
            depth_density="sparse"|"none"
        datasets:
            frame_names         str[N]
            rgb                 vlen[uint8]    JPEG bytes
            depth_clean         f16[N,H,W]     0 = invalid (sparse COLMAP depth)
            intrinsics          f32[N,3,3]
            poses               f32[N,4,4]     c2w (OpenCV)
            sparse_valid_count  i32[N]

Camera convention: OpenCV c2w (already converted at pack time).
Depth: relative (COLMAP) -- ``scale_norm = has_depth``.
"""
import json
import os
import os.path as osp

import h5py
import hdf5plugin  # noqa: F401  (registers Blosc2)
import numpy as np
from wm_common.data.storage.frames import CorruptRGB, FrameReader, read_sparse_frame

from worldmirror3.datasets.common.multiview_dataset import MultiViewDataset
from worldmirror3.datasets.common.io_utils import load_or_build_cache


# -----------------------------------------------------------------------------
from wm_common.data.storage.handles import H5FileCache
from worldmirror3.datasets.common.h5.views import copy_view as _copy_view
ALL_SCENES = [
    "building-pixsfm",
    "rubble-pixsfm",
]


class Mill19_H5_Multi(MultiViewDataset):
    """H5-backed Mill19 loader.  Drop-in replacement for Mill19_Multi."""

    _DEFAULT_VIDEO_PROB = 0.8

    def __init__(
        self,
        *args,
        ROOT,
        scenes=None,
        max_interval=20,
        nvs_sample=True,
        edge_mask_rtol=0.0,
        video_prob=None,
        block_shuffle=None,
        fix_interval_prob=None,
        **kwargs,
    ):
        self.ROOT = ROOT
        self.scene_names = scenes
        self.max_interval = max_interval
        self.nvs_sample = nvs_sample
        self.edge_mask_rtol = float(edge_mask_rtol)
        self.is_metric = False
        self.video_prob = video_prob if video_prob is not None else self._DEFAULT_VIDEO_PROB
        self.block_shuffle = block_shuffle if block_shuffle is not None else -1
        self.fix_interval_prob = fix_interval_prob if fix_interval_prob is not None else 0.7
        super().__init__(*args, **kwargs)

        self._load_metadata()
        self._h5_cache = None

    def _cache_path(self):
        return osp.join(self.ROOT, "cached_metadata_mill19_h5.json")

    def _load_metadata(self):
        cache_file = self._cache_path()

        def _load(path):
            with open(path, "r") as f:
                cached = json.load(f)
            if cached.get("version") != 1 or cached.get("root") != self.ROOT:
                raise ValueError("cache version/root mismatch")
            if not (self.scene_names is None
                    or set(cached["scenes"]).issubset(set(self.scene_names))):
                raise ValueError("cache scenes not a subset of requested scenes")
            self.scenes = cached["scenes"]
            self.num_frames_list = cached["num_frames_list"]
            self.has_depth_list = cached["has_depth_list"]

        load_or_build_cache(cache_file, _load, self._scan_h5_root,
                            self._save_cache, name="Mill19_H5")

    def _scan_h5_root(self):
        if self.scene_names is not None:
            candidates = [s + ".h5" for s in self.scene_names]
        else:
            candidates = sorted(
                fn for fn in os.listdir(self.ROOT)
                if fn.endswith(".h5") and not fn.startswith("cached_metadata")
            )

        scenes_out = []
        num_frames_list = []
        has_depth_list = []
        cut_off = max(self.num_views, 2)

        for fname in candidates:
            path = osp.join(self.ROOT, fname)
            if not osp.isfile(path):
                print(f"[Mill19_H5] missing {path}, skip")
                continue
            scene_name = fname[:-3]
            try:
                with h5py.File(path, "r", locking=False) as f:
                    n = int(f.attrs.get("num_frames", f["intrinsics"].shape[0]))
                    # H5 packed without has_depth attr; infer from dataset presence
                    # (depth dataset is named "depth"; older code expected
                    # "depth_clean") so the loader actually reads depth.
                    has_depth = bool(f.attrs.get(
                        "has_depth", ("depth" in f) or ("depth_clean" in f)))
            except Exception as e:
                print(f"[Mill19_H5] skip {path}: {e}")
                continue

            if n < cut_off:
                print(f"[Mill19_H5] skip {scene_name}: only {n} frames")
                continue

            scenes_out.append(scene_name)
            num_frames_list.append(int(n))
            has_depth_list.append(bool(has_depth))

        self.scenes = scenes_out
        self.num_frames_list = num_frames_list
        self.has_depth_list = has_depth_list

    def _save_cache(self, tmp):
        data = {
            "version": 1,
            "root": self.ROOT,
            "scenes": self.scenes,
            "num_frames_list": [int(n) for n in self.num_frames_list],
            "has_depth_list": [bool(b) for b in self.has_depth_list],
        }
        with open(tmp, "w") as f:
            json.dump(data, f, separators=(",", ":"))

    def __len__(self):
        return len(self.scenes)

    def get_image_num(self):
        return int(sum(self.num_frames_list))

    def _get_h5(self, path):
        if self._h5_cache is None:
            self._h5_cache = H5FileCache(max_open=8, libver="latest", swmr=False)
        return self._h5_cache.get(path)

    def _fetch_views(self, idx, resolution, rng, num_views, attempts=0):
        scene_name = self.scenes[idx]
        n = int(self.num_frames_list[idx])
        has_depth = bool(self.has_depth_list[idx])

        fi_start = int(rng.integers(0, n))
        all_ids = list(range(n))
        pos, is_video = self.extract_view_sequence(
            num_views,
            fi_start,
            all_ids,
            rng,
            min_interval=1,
            max_interval=self.max_interval,
            video_prob=self.video_prob,
            fix_interval_prob=self.fix_interval_prob,
            block_shuffle=self.resolve_block_shuffle(self.block_shuffle),
        )
        chosen = [all_ids[p] for p in pos]

        h5_path = osp.join(self.ROOT, scene_name + ".h5")
        try:
            f = self._get_h5(h5_path)
            reader = FrameReader(
                f, depth=has_depth and ("depth_clean" in f or "depth" in f),
                normals=getattr(self, "normal_enhancement", False), normal_key="moge_normal", align=True,
            )
            K_ds = f["intrinsics"]
            P_ds = f["poses"]
            frame_names_ds = f.get("frame_names")
        except Exception:
            if attempts < 5:
                new_idx = int(rng.integers(0, len(self)))
                return self._fetch_views(new_idx, resolution, rng, num_views, attempts + 1)
            return []

        # Always load depth for pointcloud-based scale normalization.
        # The pose-only flag only affects whether geometry losses are computed
        # downstream; depth is still needed for stable norm_factor.

        views = []
        for fi in chosen:
            fi = int(fi)
            try:
                rgb, depthmap, normal_in = read_sparse_frame(reader, fi, self.edge_mask_rtol)
            except CorruptRGB:
                break

            intrinsics = K_ds[fi].astype(np.float32).copy()
            camera_pose = P_ds[fi].astype(np.float32).copy()

            try:
                rgb_r, depth_r, intrinsics_r, normal = self._apply_crop_and_resize(
                    rgb, depthmap, intrinsics, resolution, rng=rng, info=fi,
                    normalmap=normal_in, sparse_depth=True,
                )
            except Exception:  # skip bad view (bad intrinsics/decode/shape); padded later
                break

            if not np.isfinite(camera_pose).all():
                break

            if frame_names_ds is not None:
                try:
                    fn = frame_names_ds[fi]
                    fn = fn.decode("utf-8") if isinstance(fn, bytes) else str(fn)
                except Exception:
                    fn = f"frame_{fi:06d}"
            else:
                fn = f"frame_{fi:06d}"

            views.append(dict(
                img=rgb_r,
                depthmap=depth_r.astype(np.float32),
                normals=normal,
                camera_poses=camera_pose,
                camera_intrs=intrinsics_r,
                dataset="mill19",
                label=scene_name,
                instance=f"{h5_path}::{fn}",
                is_metric=False,
                is_video=is_video,
                nvs_sample=self.nvs_sample,
                scale_norm=has_depth,
                cam_align=True,
            ))

        if len(views) != num_views:
            # Pad within this scene; re-fetch (same then random) only when empty.
            if views:
                while len(views) < num_views:
                    views.append(_copy_view(views[int(rng.integers(0, len(views)))]))
                return views
            if attempts >= 5:
                raise RuntimeError(f"No usable views in {type(self).__name__} at index {idx}")
            return self._fetch_views(idx, resolution, rng, num_views, attempts + 1)

        return views

    def __del__(self):
        try:
            if getattr(self, "_h5_cache", None) is not None:
                self._h5_cache.close_all()
        except Exception:
            pass