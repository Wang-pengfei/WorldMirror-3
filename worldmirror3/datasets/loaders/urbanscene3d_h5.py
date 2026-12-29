"""H5-backed UrbanScene3D multi-view loader.

Drop-in replacement for ``UrbanScene3D_Multi``.

H5 layout::

    {ROOT}/<scene>.h5
        attrs:
            dataset_name="urbanscene3d", format_version=2,
            scene, num_frames, height/width or variable_resolution=True,
            long_side_cap=2048, was_resized, resize_scale,
            has_moge_normal, is_metric=True, depth_unit="meter"
        datasets:
            frame_names         str[N]
            rgb                 vlen[uint8]      JPEG-90
            depth   or  depth_clean_flat + depth_shape    (when variable)
            intrinsics          f32[N,3,3]
            poses               f32[N,4,4]       c2w (OpenCV)
            moge_normal or moge_normal_flat + moge_normal_shape  (optional)
"""

import os
import os.path as osp

import h5py
import numpy as np
from wm_common.data.storage.frames import CorruptRGB, FrameReader

from worldmirror3.datasets.common.multiview_dataset import MultiViewDataset
from worldmirror3.datasets.common.h5.views import copy_view
from worldmirror3.datasets.common.io_utils import load_or_build_cache
from wm_common.data.storage.handles import H5FileCache


class UrbanScene3D_H5_Multi(MultiViewDataset):
    """H5-backed UrbanScene3D loader.  Drop-in replacement for UrbanScene3D_Multi."""

    DATASET_NAME = "urbanscene3d"

    _DEFAULT_VIDEO_PROB = 0.3

    def __init__(self, *args, ROOT, max_interval=20, video_prob=None,
                 block_shuffle=None, fix_interval_prob=None, **kwargs):
        self.ROOT = ROOT
        self.max_interval = max_interval
        self.is_metric = True
        self.video_prob = video_prob if video_prob is not None else self._DEFAULT_VIDEO_PROB
        self.block_shuffle = block_shuffle if block_shuffle is not None else -1
        self.fix_interval_prob = fix_interval_prob if fix_interval_prob is not None else 0.5
        super().__init__(*args, **kwargs)
        self._h5_cache = None
        self._load_data()

    def _cache_path(self):
        # Fold the skip-list into the cache name so editing skip_scenes.json
        # forces a rebuild instead of silently reusing a cache that still
        # contains the skipped scene (base-class helper keeps the tag format in
        # sync with the other loaders).
        sk = self._skip_cache_tag()
        return osp.join(
            self.ROOT,
            f"cached_metadata_urbanscene3d_h5_{self.num_views}views{sk}.h5",
        )

    def _read_cache(self, cache_file):
        with h5py.File(cache_file, "r", locking=False) as hf:
            self.scenes = [s.decode("utf-8") if isinstance(s, bytes) else str(s)
                           for s in hf["scenes"][:]]
            self.sceneids = hf["sceneids"][:].astype(np.int64)
            self.images = [s.decode("utf-8") if isinstance(s, bytes) else str(s)
                           for s in hf["images"][:]]
            self.start_img_ids = hf["start_img_ids"][:].astype(np.int64)
            self.scene_img_list = [np.asarray(x, dtype=np.int64) for x in hf["scene_img_list"]]

    def _load_data(self):
        cache_file = self._cache_path()
        load_or_build_cache(
            cache_file,
            self._read_cache,
            self._scan,
            self._write_cache,
            name="UrbanScene3D_H5",
        )

    def _scan(self):
        cut_off = self.num_views if not self.allow_repeat else max(self.num_views // 3, 3)
        scenes, sceneids, images = [], [], []
        scene_img_list, start_img_ids = [], []
        offset = 0
        j = 0
        for fn in sorted(os.listdir(self.ROOT)):
            if not fn.endswith(".h5") or fn.startswith("cached_metadata"):
                continue
            scene = fn[:-3]
            if self._is_scene_skipped(scene):
                continue
            path = osp.join(self.ROOT, fn)
            try:
                with h5py.File(path, "r", locking=False) as hf:
                    n = int(hf.attrs.get("num_frames", hf["intrinsics"].shape[0]))
                    names = [x.decode("utf-8") if isinstance(x, bytes) else str(x)
                             for x in hf["frame_names"][:]]
            except Exception:
                continue
            if n < cut_off:
                continue
            ids = list(np.arange(n) + offset)
            scenes.append(scene)
            scene_img_list.append(np.asarray(ids, dtype=np.int64))
            sceneids.extend([j] * n)
            images.extend(names)
            start_img_ids.extend(ids[: n - cut_off + 1])
            offset += n
            j += 1
        self.scenes = scenes
        self.sceneids = np.asarray(sceneids, dtype=np.int64)
        self.images = images
        self.start_img_ids = np.asarray(start_img_ids, dtype=np.int64)
        self.scene_img_list = scene_img_list

    def _write_cache(self, tmp_path):
        vlen_i64 = h5py.vlen_dtype(np.dtype("int64"))
        str_dt = h5py.string_dtype(encoding="utf-8")
        with h5py.File(tmp_path, "w", locking=False) as hf:
            hf.create_dataset("scenes", data=np.array(self.scenes, dtype=object),
                              dtype=str_dt, compression="lzf", chunks=True)
            hf.create_dataset("sceneids", data=self.sceneids, compression="lzf", chunks=True)
            hf.create_dataset("images", data=np.array(self.images, dtype=object),
                              dtype=str_dt, compression="lzf", chunks=True)
            hf.create_dataset("start_img_ids", data=self.start_img_ids,
                              compression="lzf", chunks=True)
            ds = hf.create_dataset("scene_img_list", (len(self.scene_img_list),), dtype=vlen_i64)
            for i, arr in enumerate(self.scene_img_list):
                ds[i] = arr

    def __len__(self):
        return len(self.start_img_ids)

    def get_image_num(self):
        return len(self.images)

    def _get_h5(self, path):
        if self._h5_cache is None:
            self._h5_cache = H5FileCache(max_open=8, libver="latest")
        return self._h5_cache.get(path)

    def _fetch_views(self, idx, resolution, rng, num_views, attempts=0):
        start_id = int(self.start_img_ids[idx % len(self.start_img_ids)])
        scene_id = int(self.sceneids[start_id])
        all_image_ids = self.scene_img_list[scene_id]
        pos, ordered_video = self.extract_view_sequence(
            num_views, start_id, all_image_ids.tolist(), rng,
            max_interval=self.max_interval, video_prob=self.video_prob,
            block_shuffle=self.resolve_block_shuffle(self.block_shuffle),
            fix_interval_prob=self.fix_interval_prob,
        )
        image_idxs = np.array(all_image_ids)[pos]
        scene = self.scenes[scene_id]
        h5_path = osp.join(self.ROOT, scene + ".h5")
        f = self._get_h5(h5_path)
        reader = FrameReader(f, normals=bool(f.attrs.get("has_moge_normal", False)))
        K_ds = f["intrinsics"]
        P_ds = f["poses"]
        first_global = int(all_image_ids[0])

        views = []
        for view_idx in image_idxs:
            local = int(view_idx) - first_global
            basename = self.images[int(view_idx)]

            try:
                rgb, depth, normal = reader.read_raw(local)
            except CorruptRGB:
                continue
            np.nan_to_num(depth, copy=False, posinf=0, neginf=0)
            if normal is not None:
                normal = normal.astype(np.float32)
                if normal.any() or reader.normal_shape is not None:
                    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-6)
                else:
                    normal = None

            K = K_ds[local].astype(np.float32).copy()
            c2w = P_ds[local].astype(np.float32).copy()

            try:
                rgb, depth, K, normal = self._apply_crop_and_resize(
                    rgb, depth, K, resolution, rng=rng, info=int(view_idx), normalmap=normal, sparse_depth=True,
                )
            except Exception:  # skip bad view (bad intrinsics/decode/shape); padded later
                continue

            views.append(dict(
                img=rgb,
                depthmap=depth.astype(np.float32),
                normals=normal,
                camera_poses=c2w,
                camera_intrs=K,
                dataset="urbanscene3d",
                label=f"{scene}/{basename}",
                instance=f"{h5_path}::{basename}",
                is_metric=self.is_metric,
                is_video=ordered_video,
                nvs_sample=True,
                scale_norm=True,
                cam_align=True,
            ))

        # Pad within this scene when we have views; random-retry a different
        # scene only when empty (avoid cross-scene fallback on partial shortfall).
        if not views and attempts < 5:
            new_idx = int(rng.integers(0, len(self.start_img_ids)))
            return self._fetch_views(new_idx, resolution, rng, num_views, attempts + 1)
        while len(views) < num_views and views:
            views.append(copy_view(views[int(rng.integers(0, len(views)))]))
        assert len(views) == num_views
        return views

    def __del__(self):
        try:
            if getattr(self, "_h5_cache", None) is not None:
                self._h5_cache.close_all()
        except Exception:
            pass
