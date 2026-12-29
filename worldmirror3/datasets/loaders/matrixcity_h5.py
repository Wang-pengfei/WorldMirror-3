"""H5-backed MatrixCity multi-view loader.

Drop-in replacement for ``MatrixCity_Multi`` when
subscenes have been packed by
the native H5 packer.

Layout: one H5 per "{type}/{subscene}.h5" (type in aerial/street).
Schema: h5_common standard (rgb JPEG-95, depth f16 cleaned at pack [cm->m,
sky(65504-sentinel)=-1, edge/p98-far=0], normal f16, intrinsics/poses f32). poses are
ALREADY converted to OpenCV with +100x translation at pack time. metric.
__len__ x10-inflated (idx //= 10 then % len). block_shuffle=16; per-scene
max_interval (street vs aerial).
"""
import os
import os.path as osp

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

from wm_common.data.storage.frames import read_frame
from worldmirror3.datasets.common.multiview_dataset import MultiViewDataset
from worldmirror3.datasets.common.io_utils import load_or_build_cache
from wm_common.data.storage.handles import H5FileCache


class MatrixCity_H5_Multi(MultiViewDataset):
    """H5-backed MatrixCity.  Drop-in replacement for MatrixCity_Multi."""

    CACHE_VERSION = 1
    _DEFAULT_VIDEO_PROB = 1.0

    def __init__(self, *args, ROOT, split="train", video=False,
                 street_max_interval=2, aerial_max_interval=4, nvs_sample=True,
                 edge_mask_rtol=0.05, video_prob=None, block_shuffle=None,
                 fix_interval_prob=None, max_interval=None, **kwargs):
        self.ROOT = ROOT
        self.video = video
        self.is_metric = True
        # A single max_interval (e.g. from the viewer UI, which can't set the two
        # per-domain knobs) overrides BOTH street and aerial. Otherwise use the
        # per-domain defaults resolved in _max_interval_for_scene.
        if max_interval is not None:
            street_max_interval = aerial_max_interval = int(max_interval)
        self.max_interval = int(max_interval) if max_interval is not None else None
        self.street_max_interval = int(street_max_interval)
        self.aerial_max_interval = int(aerial_max_interval)
        self.nvs_sample = nvs_sample
        self.edge_mask_rtol = float(edge_mask_rtol)
        self.split = split
        super().__init__(*args, **kwargs)
        self.split = split
        self.video_prob = video_prob if video_prob is not None else (1.0 if self.video else 0.5)
        self.block_shuffle = block_shuffle if block_shuffle is not None else 16
        self.fix_interval_prob = fix_interval_prob if fix_interval_prob is not None else (0.9 if self.video else 0.5)
        self._load_data()
        self._h5_cache = None

    def _cache_path(self):
        nv = f"_{self.num_views}views" + ("_repeat" if self.allow_repeat else "")
        return osp.join(self.ROOT, f"cached_metadata_matrixcity_h5_v{self.CACHE_VERSION}_{self.split}{nv}.h5")

    def _max_interval_for_scene(self, scene_name):
        if scene_name.startswith("street"):
            return self.street_max_interval
        return self.aerial_max_interval

    def _scan_subscenes(self):
        """[(scene_rel, abs_h5)] mirroring source: sorted(type)/sorted(sub)."""
        out = []
        types = sorted(d for d in os.listdir(self.ROOT) if osp.isdir(osp.join(self.ROOT, d)))
        for typ in types:
            tdir = osp.join(self.ROOT, typ)
            subs = sorted(f[:-3] for f in os.listdir(tdir) if f.endswith(".h5"))
            for sub in subs:
                out.append((f"{typ}/{sub}", osp.join(tdir, sub + ".h5")))
        return out

    def _load_data(self):
        cache_file = self._cache_path()

        def _load(path):
            with h5py.File(path, "r") as hf:
                self.scenes = [s.decode("utf-8") for s in hf["scenes"][:]]
                self.sceneids = hf["sceneids"][:].astype(np.int64)
                self.images = [s.decode("utf-8") for s in hf["images"][:]]
                self.start_img_ids = hf["start_img_ids"][:].astype(np.int64)
                self.scene_img_list = [np.array(x, dtype=np.int64) for x in hf["scene_img_list"]]

        def _build():
            offset = 0
            scenes, sceneids, images, scene_img_list, start_img_ids = [], [], [], [], []
            j = 0
            for scene_rel, h5p in self._scan_subscenes():
                try:
                    with h5py.File(h5p, "r", locking=False) as f:
                        num_imgs = int(f.attrs["num_frames"])
                        frame_names = [
                            x.decode("utf-8") if isinstance(x, bytes) else str(x)
                            for x in f["frame_names"][:]
                        ]
                except Exception as e:
                    print(f"[MatrixCity_H5] skip {h5p}: {e}")
                    continue
                cut_off = self.num_views if not self.allow_repeat else max(self.num_views // 3, 3)
                if num_imgs < cut_off:
                    continue
                img_ids = list(np.arange(num_imgs, dtype=np.int64) + offset)
                start_ids_ = img_ids[: num_imgs - cut_off + 1]
                scenes.append(scene_rel)
                scene_img_list.append(np.array(img_ids, dtype=np.int64))
                sceneids.extend([j] * num_imgs)
                images.extend(frame_names)
                start_img_ids.extend(start_ids_)
                offset += num_imgs; j += 1

            self.scenes = scenes
            self.sceneids = np.array(sceneids, dtype=np.int64)
            self.images = images
            self.scene_img_list = [np.array(x, dtype=np.int64) for x in scene_img_list]
            self.start_img_ids = np.array(start_img_ids, dtype=np.int64)

        load_or_build_cache(cache_file, _load, _build, self._write_cache, name="MatrixCity_H5")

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
        return len(self.start_img_ids) * 10

    def get_image_num(self):
        return len(self.images)

    def _get_h5(self, scene_id):
        if self._h5_cache is None:
            self._h5_cache = H5FileCache(max_open=8, libver="latest", swmr=False)
        return self._h5_cache.get(osp.join(self.ROOT, self.scenes[scene_id] + ".h5"))

    def _local_index(self, view_global_id, scene_id):
        return int(view_global_id) - int(self.scene_img_list[scene_id][0])

    def _fetch_views(self, idx, resolution, rng, num_views, attempts=0, *args, **kwargs):
        idx = idx // 10
        idx = int(idx % len(self.start_img_ids))
        start_id = int(self.start_img_ids[idx])
        scene_id = int(self.sceneids[start_id])
        scene_name = self.scenes[scene_id]
        all_image_ids = self.scene_img_list[scene_id]
        max_interval = self._max_interval_for_scene(scene_name)

        pos, ordered_video = self.extract_view_sequence(
            num_views, start_id, all_image_ids.tolist(), rng,
            max_interval=max_interval,
            video_prob=self.video_prob,
            fix_interval_prob=self.fix_interval_prob,
            block_shuffle=self.resolve_block_shuffle(self.block_shuffle),
        )
        image_idxs = np.array(all_image_ids)[pos]

        views = []
        for view_idx in image_idxs:
            scene_id = int(self.sceneids[view_idx])
            scene_name_v = self.scenes[scene_id]
            scene_dir = osp.join(self.ROOT, scene_name_v)
            f = self._get_h5(scene_id)
            li = self._local_index(view_idx, scene_id)

            rgb_image, depthmap, normal = read_frame(f, li)
            intrinsics = f["intrinsics"][li].astype(np.float32)
            camera_pose = f["poses"][li].astype(np.float32)   # already in OpenCV coordinates, metres

            rgb_path = self.images[view_idx]
            rgb_image, depthmap, intrinsics, normal = self._apply_crop_and_resize(
                rgb_image, depthmap, intrinsics, resolution,
                rng=rng, info=f"{scene_name_v}/{rgb_path}", normalmap=normal,
            )

            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap.astype(np.float32),
                    normals=(np.asarray(normal, dtype=np.float32) if normal is not None else None),
                    camera_poses=camera_pose.astype(np.float32),
                    camera_intrs=intrinsics.astype(np.float32),
                    dataset="matrixcity",
                    label=scene_name_v + "/" + rgb_path,
                    instance=osp.join(scene_dir, rgb_path),
                    is_metric=self.is_metric,
                    is_video=ordered_video,
                    nvs_sample=self.nvs_sample,
                    scale_norm=True,
                    cam_align=True,
                )
            )
        assert len(views) == num_views
        return views

    def __del__(self):
        try:
            if getattr(self, "_h5_cache", None) is not None:
                self._h5_cache.close_all()
        except Exception:
            pass
