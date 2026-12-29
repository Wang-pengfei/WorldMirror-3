"""H5-backed SceneNet RGB-D multi-view loader.

Drop-in MultiViewDataset for SceneNet packed by
the native H5 packer.

Layout: ONE H5 per trajectory at {ROOT}/train_{split}/{scene}.h5. A SceneNet
trajectory is ONE continuous rendered fly-through (300 views in a shared world
frame) -> standard Pattern-A video sampling (sliding start_img_ids over the
single sequence), like tartanair_h5. Schema (h5_common, format_version=1):
    attrs: num_frames(=300), height(240), width(320), dataset_name="SceneNet",
           normal_source="depth2normal", normal_encoding="uint8", is_metric=1,
           depth_type="zbuffer" (along-ray converted at pack), split, render_path
    rgb        vlen[uint8]     JPEG-95
    depth      float16 [N,H,W] metres, invalid=0 (indoor, no sky)
    normal     uint8   [N,H,W,3]
    intrinsics float32 [N,3,3]  (hfov60/vfov45: fx=277.13, fy=289.71, cx=160, cy=120)
    poses      float32 [N,4,4]  c2w OpenCV (camera_to_world_with_pose)
    frame_idx  int32   [N]      source frame_num (0,25,...,7475)
"""
import os
import os.path as osp
import time

import h5py
import hdf5plugin  # noqa: F401  (registers Blosc2 BEFORE h5py reads)
import numpy as np

from worldmirror3.datasets.common.multiview_dataset import MultiViewDataset
from worldmirror3.datasets.common.io_utils import load_or_build_cache
from worldmirror3.datasets.common.h5.views import copy_view
from wm_common.data.storage.frames import FrameReader
from wm_common.data.storage.handles import H5FileCache


class SceneNet_H5_Multi(MultiViewDataset):
    """SceneNet RGB-D, backed by per-trajectory HDF5 (single-sequence Pattern A)."""

    CACHE_VERSION = 1

    _DEFAULT_VIDEO_PROB = 1.0

    def __init__(self, ROOT, *args, video=True, max_interval=10, nvs_sample=True,
                 scan_workers=32, video_prob=None, block_shuffle=None,
                 fix_interval_prob=None, **kwargs):
        self.ROOT = ROOT
        self.video = video
        self.is_metric = True
        self.max_interval = max_interval
        self.nvs_sample = nvs_sample
        self.scan_workers = scan_workers
        self.video_prob = video_prob if video_prob is not None else (1.0 if self.video else 0.8)
        self.block_shuffle = block_shuffle if block_shuffle is not None else 16
        self.fix_interval_prob = fix_interval_prob if fix_interval_prob is not None else (0.9 if self.video else 0.8)
        self._h5_cache = None
        super().__init__(*args, **kwargs)
        self._load_data()

    def _cache_path(self):
        return osp.join(
            self.ROOT,
            f"cached_metadata_scenenet_h5_v{self.CACHE_VERSION}_{self.num_views}views.h5",
        )

    def _scan_h5_files(self):
        out = []
        root_abs = osp.abspath(self.ROOT)
        for dirpath, _, filenames in os.walk(root_abs):
            for fn in filenames:
                if fn.endswith(".h5") and not fn.startswith("cached_metadata"):
                    abs_h5 = osp.join(dirpath, fn)
                    rel = osp.relpath(abs_h5, root_abs)[:-3]
                    out.append((rel, abs_h5))
        out.sort()
        return out

    def _load_data(self):
        cache_file = self._cache_path()

        def _load(path):
            print(f"[SceneNet_H5] loading cache {path}")
            with h5py.File(path, "r") as hf:
                self.scenes = [s.decode("utf-8") for s in hf["scenes"][:]]
                self.sceneids = hf["sceneids"][:].astype(np.int64)
                self.images = [s.decode("utf-8") for s in hf["images"][:]]
                self.start_img_ids = hf["start_img_ids"][:].astype(np.int64)
                self.scene_img_list = [np.array(x, dtype=np.int64) for x in hf["scene_img_list"]]

        load_or_build_cache(cache_file, _load, self._build_metadata,
                            self._write_cache, name="SceneNet_H5")

    def _build_metadata(self):
        from concurrent.futures import ThreadPoolExecutor, as_completed

        pairs = self._scan_h5_files()
        if not pairs:
            raise FileNotFoundError(f"No .h5 under {self.ROOT}")

        def _read(args):
            rel, abs_h5 = args
            try:
                import hdf5plugin as _hp  # noqa
                import h5py as _h5
                with _h5.File(abs_h5, "r", locking=False) as f:
                    n = int(f.attrs["num_frames"])
                return rel, abs_h5, n
            except Exception as e:
                print(f"[SceneNet_H5] skip {rel}: {e}")
                return None

        t0 = time.time()
        print(f"[SceneNet_H5] scanning {len(pairs)} H5 (workers={self.scan_workers})...")
        raw = {}
        with ThreadPoolExecutor(max_workers=self.scan_workers) as ex:
            futs = {ex.submit(_read, p): p[0] for p in pairs}
            for fut in as_completed(futs):
                r = fut.result()
                if r:
                    raw[r[0]] = (r[1], r[2])
        print(f"[SceneNet_H5] scan done in {time.time()-t0:.1f}s ({len(raw)}/{len(pairs)} readable)")

        cut_off = self.num_views if not self.allow_repeat else max(self.num_views // 3, 3)
        offset = 0
        scenes, sceneids, images, scene_img_list, start_img_ids = [], [], [], [], []
        j = 0
        for rel, abs_h5 in pairs:          # sorted -> deterministic
            if rel not in raw:
                continue
            _, num_imgs = raw[rel]
            if num_imgs < cut_off:
                continue
            img_ids = list(np.arange(num_imgs, dtype=np.int64) + offset)
            start_ids_ = img_ids[: num_imgs - cut_off + 1]
            scenes.append(rel)
            scene_img_list.append(np.array(img_ids, dtype=np.int64))
            sceneids.extend([j] * num_imgs)
            images.extend([str(i) for i in range(num_imgs)])   # local frame slot
            start_img_ids.extend(start_ids_)
            offset += num_imgs
            j += 1

        self.scenes = scenes
        self.sceneids = np.array(sceneids, dtype=np.int64)
        self.images = images
        self.start_img_ids = np.array(start_img_ids, dtype=np.int64)
        self.scene_img_list = [np.array(x, dtype=np.int64) for x in scene_img_list]
        print(f"[SceneNet_H5] {len(self.scenes)} trajectories, {offset} frames, "
              f"{len(self.start_img_ids)} start positions")

    def _write_cache(self, tmp):
        vlen_i64 = h5py.vlen_dtype(np.dtype("int64"))
        str_dt = h5py.string_dtype(encoding="utf-8")
        with h5py.File(tmp, "w") as hf:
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

    def get_stats(self):
        return f"{len(self)} groups of views"

    def _get_h5(self, path):
        if self._h5_cache is None:
            self._h5_cache = H5FileCache(max_open=8)
        return self._h5_cache.get(path)

    def _local_index(self, view_global_id, scene_id):
        return int(view_global_id) - int(self.scene_img_list[scene_id][0])

    def _fetch_views(self, idx, resolution, rng, num_views):
        start_id = self.start_img_ids[idx]
        scene_id = self.sceneids[start_id]
        all_image_ids = self.scene_img_list[scene_id]
        pos, ordered_video = self.extract_view_sequence(
            num_views, start_id, all_image_ids.tolist(), rng,
            max_interval=self.max_interval,
            video_prob=self.video_prob,
            fix_interval_prob=self.fix_interval_prob,
            block_shuffle=self.resolve_block_shuffle(self.block_shuffle),
        )
        image_idxs = np.array(all_image_ids)[pos]

        scene_rel = self.scenes[scene_id]
        h5_path = osp.join(self.ROOT, scene_rel + ".h5")
        f = self._get_h5(h5_path)
        reader = FrameReader(f)
        K_ds, P_ds = f["intrinsics"], f["poses"]

        views = []
        for view_global_id in image_idxs:
            li = self._local_index(view_global_id, scene_id)
            image, depth, normal = reader.read(li)
            depth = np.nan_to_num(depth, nan=0, posinf=0, neginf=0)
            intrinsics = K_ds[li].astype(np.float32).copy()
            camera_pose = P_ds[li].astype(np.float32).copy()
            try:
                image, depth, intrinsics, normal = self._apply_crop_and_resize(
                    image, depth, intrinsics, resolution, rng=rng,
                    info=(scene_rel, li), normalmap=normal,
                )
            except Exception:  # skip bad view (bad intrinsics/decode/shape); padded later
                continue
            views.append(dict(
                img=image, depthmap=depth, normals=normal,
                camera_poses=camera_pose, camera_intrs=intrinsics,
                dataset="SceneNet", label=scene_rel,
                instance=f"{scene_rel}/{li}",
                is_metric=self.is_metric, is_video=ordered_video,
                nvs_sample=self.nvs_sample, scale_norm=True, cam_align=True,
            ))
        while 0 < len(views) < num_views:
            views.append(copy_view(views[-1]))
        assert len(views) == num_views
        return views

    def __del__(self):
        try:
            if getattr(self, "_h5_cache", None) is not None:
                for fh in self._h5_cache.cache.values():
                    try:
                        fh.close()
                    except Exception:
                        pass
        except Exception:
            pass
