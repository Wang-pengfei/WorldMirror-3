"""H5-backed SAIL-VOS 3D multi-view loader.

Drop-in replacement for `SailVos_Multi` when the
dataset has been packed by
``python -m wm_common.datasets multiview sailvos``.

Layout expected (one H5 per scene, per split)::

    {ROOT}/{split}/<scene>.h5
        attrs:
            dataset_name="sailvos", format_version=1,
            scene=<str>, num_frames=N,
            height_rgb=800, width_rgb=1280,
            height_depth=800, width_depth=1280,
            rgb_jpeg_quality=int,
            is_metric=True,
            edge_filter_applied=False,
            sky_sentinel="zero", depth_unit="meter",
            invalid_sentinel="zero", depth_density="dense"
        datasets:
            frame_names    str[N]
            rgb            vlen[uint8]      JPEG bytes
            depth_clean    f16[N, 800, 1280]   metric metres (0=sky/invalid)
            intrinsics     f32[N, 3, 3]     OpenCV K (cx=640, cy=400)
            poses          f32[N, 4, 4]     c2w (OpenCV, +Z forward, Y down)

Camera convention: OpenCV c2w (already converted at pack time).
Depth: metric metres -- ``is_metric = True``, ``scale_norm = True``.
"""
import os
import os.path as osp
import time

import h5py
import hdf5plugin  # noqa: F401  (registers Blosc2)
import numpy as np
from wm_common.data.storage.frames import CorruptRGB, FrameReader

from worldmirror3.datasets.common.multiview_dataset import MultiViewDataset
from worldmirror3.datasets.common.io_utils import load_or_build_cache
from worldmirror3.datasets.common.h5.views import copy_view


# -----------------------------------------------------------------------------
# Per-worker LRU cache of open H5 file handles
# -----------------------------------------------------------------------------
from wm_common.data.storage.handles import H5FileCache


class SailVos_H5_Multi(MultiViewDataset):
    """H5-backed SAIL-VOS 3D loader.  Drop-in replacement for SailVos_Multi.

    Args:
        ROOT: H5 root.
              Layout: {ROOT}/{split}/<scene>.h5
        video / max_interval / nvs_sample: passed through to view dict.
    """

    DATASET_NAME = "sailvos"

    _DEFAULT_VIDEO_PROB = 0.9

    def __init__(self, *args, ROOT, video=True, max_interval=20,
                 nvs_sample=True, video_prob=None, block_shuffle=None,
                 fix_interval_prob=None, **kwargs):
        self.ROOT = ROOT
        self.video = video
        self.max_interval = max_interval
        self.nvs_sample = nvs_sample
        self.is_metric = True
        self.video_prob = video_prob if video_prob is not None else (0.9 if self.video else 0.5)
        self.block_shuffle = block_shuffle if block_shuffle is not None else -1
        self.fix_interval_prob = fix_interval_prob if fix_interval_prob is not None else (0.7 if self.video else 0.5)
        super().__init__(*args, **kwargs)
        assert self.split in ("train", "val"), \
            f"split must be train/val, got {self.split}"

        self._load_data()
        self._h5_cache = None  # lazy init per worker

    # ── Metadata cache ───────────────────────────────────────────────────────
    def _cache_path(self):
        return osp.join(self.ROOT,
                        f"cached_metadata_sailvos_h5_{self.split}.h5")

    def _split_dir(self):
        return osp.join(self.ROOT, self.split)

    def _read_cache(self, cache_file):
        with h5py.File(cache_file, "r", locking=False) as hf:
            self.scenes = [s.decode("utf-8") if isinstance(s, bytes) else str(s)
                           for s in hf["scenes"][:]]
            self.sceneids = hf["sceneids"][:].astype(np.int64)
            self.images = [s.decode("utf-8") if isinstance(s, bytes) else str(s)
                           for s in hf["images"][:]]
            self.start_img_ids = hf["start_img_ids"][:].astype(np.int64)
            self.scene_img_list = [
                np.asarray(x, dtype=np.int64) for x in hf["scene_img_list"]
            ]
        self._total_views = len(self.images)

    def _load_data(self):
        cache_file = self._cache_path()

        def _load(path):
            t0 = time.time()
            self._read_cache(path)
            print(f"[SailVos_H5] Cache loaded: "
                  f"{len(self.scenes)} scenes, "
                  f"{self._total_views} frames in "
                  f"{time.time()-t0:.1f}s")

        def _build():
            t0 = time.time()
            print(f"[SailVos_H5][Rank 0] Scanning {self._split_dir()}")
            self._scan_h5_root()
            print(f"[SailVos_H5][Rank 0] Scanned {len(self.scenes)} scenes / "
                  f"{self._total_views} frames in {time.time()-t0:.1f}s")

        load_or_build_cache(cache_file, _load, _build, self._write_cache,
                            name="SailVos_H5", max_retries=20)

    def _scan_h5_root(self):
        """Open each {split}/<scene>.h5 once, read attrs + frame_names."""
        split_dir = self._split_dir()
        if not osp.isdir(split_dir):
            raise FileNotFoundError(
                f"[SailVos_H5] split dir not found: {split_dir}"
            )

        cut_off = (self.num_views if not self.allow_repeat
                   else max(self.num_views // 3, 3))

        scenes_out = []
        sceneids = []
        images = []
        scene_img_list = []
        start_img_ids = []
        offset = 0
        j = 0

        for fname in sorted(os.listdir(split_dir)):
            if not fname.endswith(".h5"):
                continue
            scene = fname[:-3]
            path = osp.join(split_dir, fname)
            try:
                with h5py.File(path, "r", locking=False) as f:
                    n = int(f.attrs.get("num_frames",
                                        f["intrinsics"].shape[0]))
                    frame_names = [
                        x.decode("utf-8") if isinstance(x, bytes) else str(x)
                        for x in f["frame_names"][:]
                    ]
            except Exception as e:
                print(f"[SailVos_H5] skip {path}: {e}")
                continue

            if n < cut_off:
                continue

            ids = list(np.arange(n) + offset)
            scenes_out.append(scene)
            scene_img_list.append(np.asarray(ids, dtype=np.int64))
            sceneids.extend([j] * n)
            images.extend(frame_names)
            start_img_ids.extend(ids[: n - cut_off + 1])
            offset += n
            j += 1

        self.scenes = scenes_out
        self.sceneids = np.asarray(sceneids, dtype=np.int64)
        self.images = images
        self.start_img_ids = np.asarray(start_img_ids, dtype=np.int64)
        self.scene_img_list = scene_img_list
        self._total_views = len(images)

    def _write_cache(self, tmp):
        vlen_i64 = h5py.vlen_dtype(np.dtype("int64"))
        str_dt = h5py.string_dtype(encoding="utf-8")
        with h5py.File(tmp, "w", locking=False) as hf:
            hf.create_dataset(
                "scenes",
                data=np.array(self.scenes, dtype=object),
                dtype=str_dt, compression="lzf", chunks=True,
            )
            hf.create_dataset(
                "sceneids", data=self.sceneids,
                compression="lzf", chunks=True,
            )
            hf.create_dataset(
                "images",
                data=np.array(self.images, dtype=object),
                dtype=str_dt, compression="lzf", chunks=True,
            )
            hf.create_dataset(
                "start_img_ids", data=self.start_img_ids,
                compression="lzf", chunks=True,
            )
            ds = hf.create_dataset(
                "scene_img_list",
                (len(self.scene_img_list),), dtype=vlen_i64,
            )
            for i, arr in enumerate(self.scene_img_list):
                ds[i] = arr

    # ── Dataset interface ────────────────────────────────────────────────────
    def __len__(self):
        return len(self.start_img_ids)

    def get_image_num(self):
        return self._total_views

    # ── Runtime helpers ──────────────────────────────────────────────────────
    def _get_h5(self, path):
        if self._h5_cache is None:
            self._h5_cache = H5FileCache(max_open=8, libver="latest", swmr=False)
        return self._h5_cache.get(path)

    def _local_index(self, view_global_id, scene_id):
        first_global = int(self.scene_img_list[scene_id][0])
        return int(view_global_id) - first_global

    # ── View fetching ────────────────────────────────────────────────────────
    def _fetch_views(self, idx, resolution, rng, num_views, attempts=0):
        start_id = int(self.start_img_ids[idx % len(self.start_img_ids)])
        scene_id = int(self.sceneids[start_id])
        all_image_ids = self.scene_img_list[scene_id]

        pos, ordered_video = self.extract_view_sequence(
            num_views, start_id, all_image_ids.tolist(), rng,
            max_interval=self.max_interval,
            video_prob=self.video_prob,
            block_shuffle=self.resolve_block_shuffle(self.block_shuffle),
            fix_interval_prob=self.fix_interval_prob,
        )
        image_idxs = np.array(all_image_ids)[pos]

        scene_name = self.scenes[scene_id]
        h5_path = osp.join(self._split_dir(), scene_name + ".h5")
        try:
            f = self._get_h5(h5_path)
            reader = FrameReader(f, depth_key="depth" if "depth" in f else "depth_clean")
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
            view_global_id = int(view_global_id)
            local_idx = self._local_index(view_global_id, scene_id)

            try:
                rgb, depthmap, normal_in = reader.read(local_idx)
            except CorruptRGB:
                continue
            np.nan_to_num(depthmap, copy=False, posinf=0, neginf=0)
            if normal_in is not None:
                normal_in[depthmap <= 0] = 0

            intrinsics = K_ds[local_idx].astype(np.float32).copy()
            camera_pose = P_ds[local_idx].astype(np.float32).copy()

            try:
                rgb, depthmap, intrinsics, normal = self._apply_crop_and_resize(
                    rgb, depthmap, intrinsics, resolution, rng=rng,
                    info=f"{scene_name}/{self.images[view_global_id]}",
                    normalmap=normal_in,
                )
            except Exception:  # skip bad view (bad intrinsics/decode/shape); padded later
                continue

            if (depthmap > 0.0).sum() == 0 or not np.isfinite(camera_pose).all():
                continue

            basename = self.images[view_global_id]
            views.append(dict(
                img=rgb,
                depthmap=depthmap.astype(np.float32),
                normals=normal,
                camera_poses=camera_pose,
                camera_intrs=intrinsics,
                dataset="sailvos",
                label=f"{scene_name}/{basename}",
                instance=f"{h5_path}::{basename}",
                is_metric=self.is_metric,
                is_video=ordered_video,
                nvs_sample=self.nvs_sample,
                scale_norm=True,
                cam_align=True,
            ))

        if len(views) < num_views:
            # Pad within this scene; only random-retry a different scene when
            # empty (avoid cross-scene fallback on partial shortfall).
            if views:
                while len(views) < num_views:
                    views.append(copy_view(views[int(rng.integers(0, len(views)))]))
            elif attempts < 5:
                new_idx = int(rng.integers(0, len(self.start_img_ids)))
                return self._fetch_views(new_idx, resolution, rng, num_views,
                                         attempts + 1)

        assert len(views) == num_views, \
            f"[SailVos_H5] expected {num_views} views, got {len(views)}"
        return views

    def __del__(self):
        try:
            if getattr(self, "_h5_cache", None) is not None:
                self._h5_cache.close_all()
        except Exception:
            pass
