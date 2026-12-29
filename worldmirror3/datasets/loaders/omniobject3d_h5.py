"""H5-backed OmniObject3D multi-view loader.

Drop-in replacement for ``OmniObject3D_Multi``
when scenes have been packed by
``python -m wm_common.datasets multiview omniobject3d``.

Layout: one H5 per scene "{scene}.h5".
Schema: h5_common standard (rgb JPEG-95, depth f16 (sky=-1, >10 clamped at pack),
normal f16, intrinsics/poses f32). is_metric=False. dataset="OmniObject3D".

start_img_ids is a list of (scene, global_id) tuples (matches the source).
Runtime selection uses the object's precomputed streaming-covis sidecar.
"""
import os
import os.path as osp

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
from wm_common.data.storage.frames import read_frame

from worldmirror3.datasets.common.h5.h5_bg import (
    sample_object_background, apply_object_background,
)
from worldmirror3.datasets.common.multiview_dataset import MultiViewDataset
from worldmirror3.datasets.common.io_utils import load_or_build_cache
from wm_common.data.storage.handles import H5FileCache
from worldmirror3.datasets.common.h5.streaming_covis_mixin import H5StreamingCovisMixin


class OmniObject3D_H5_Multi(H5StreamingCovisMixin, MultiViewDataset):
    """H5-backed OmniObject3D.  Drop-in replacement for OmniObject3D_Multi."""

    CACHE_VERSION = 2
    MIN_COVIS_SCENE_VIEWS = 8
    def __init__(self, *args, ROOT, video=False, nvs_sample=True,
                 pose_sort=False, iou_threshold=0.5, depth_subsample=8,
                 depth_percentile=90.0, depth_tol=0.01, sort_method="mst",
                 dist_weight_alpha=0.0, video_prob=None, block_shuffle=None,
                 fix_interval_prob=None, max_interval=None,
                 covis_dirname="covis_matrix", covis_min_score=0.1,
                 covis_score_power=2.0, covis_pad_repeat=True, **kwargs):
        self.ROOT = ROOT
        self.video = video
        self.nvs_sample = nvs_sample
        self.is_metric = False
        self.pose_sort = pose_sort
        self.iou_threshold = iou_threshold
        self.depth_subsample = depth_subsample
        self.depth_percentile = depth_percentile
        self.depth_tol = depth_tol
        self.sort_method = sort_method
        self.dist_weight_alpha = dist_weight_alpha
        # Direct parent is MultiViewDataset (no max_interval kwarg). Consume
        # here; default preserves the loader's original hard-coded 100 that
        # _fetch_views used to pass verbatim.
        self.max_interval = 100 if max_interval is None else int(max_interval)
        super().__init__(*args, **kwargs)
        # Legacy ordering knobs and pose_sort are accepted for config/API
        # compatibility but no longer affect this unordered render set.
        self._init_streaming_covis(
            covis_dirname=covis_dirname,
            covis_min_score=covis_min_score,
            covis_score_power=covis_score_power,
            covis_pad_repeat=covis_pad_repeat,
        )
        self._load_data()
        self._h5_cache = None

    def _cache_path(self):
        nv = "" if self.num_views <= 24 else f"_{self.num_views}views"
        return osp.join(self.ROOT, f"cached_metadata_omniobject3d_h5_v{self.CACHE_VERSION}{nv}.h5")

    def _scan_scenes(self):
        return sorted(
            f[:-3] for f in os.listdir(self.ROOT)
            if f.endswith(".h5") and not f.startswith("cached_metadata_")
        )

    def _load_data(self):
        cache_file = self._cache_path()

        def _load(path):
            with h5py.File(path, "r") as hf:
                self.scenes = list(map(lambda x: x.decode("utf-8"), hf["scenes"][:]))
                self.sceneids = hf["sceneids"][:].astype(np.int64)
                self.images = list(map(lambda x: x.decode("utf-8"), hf["images"][:]))
                self.start_img_ids = [
                    (s.decode("utf-8"), int(i))
                    for s, i in zip(hf["start_img_ids_scenes"][:], hf["start_img_ids_ids"][:])
                ]
                self.scene_img_list = [np.array(x, dtype=np.int64) for x in hf["scene_img_list"]]

        def _build():
            offset = 0
            scenes, sceneids, images, scene_img_list, start_img_ids = [], [], [], [], []
            j = 0
            for scene in self._scan_scenes():
                h5p = osp.join(self.ROOT, scene + ".h5")
                try:
                    with h5py.File(h5p, "r", locking=False) as f:
                        num_imgs = int(f.attrs["num_frames"])
                        frame_names = [
                            x.decode("utf-8") if isinstance(x, bytes) else str(x)
                            for x in f["frame_names"][:]
                        ]
                except Exception as e:
                    print(f"[OmniObject3D_H5] skip {h5p}: {e}")
                    continue
                # Each object has 100 unique views. Keep it available for
                # 256/320-view training; the connected frontier pads repeats.
                cut_off = self.MIN_COVIS_SCENE_VIEWS
                if num_imgs < cut_off:
                    continue
                img_ids = list(np.arange(num_imgs) + offset)
                start_ids_ = img_ids[: num_imgs - cut_off + 1]
                start_img_ids.extend([(scene, _id) for _id in start_ids_])
                sceneids.extend([j] * num_imgs)
                images.extend(frame_names)
                scenes.append(scene)
                scene_img_list.append(img_ids)
                offset += num_imgs; j += 1

            self.scenes = scenes
            self.sceneids = np.array(sceneids, dtype=np.int64)
            self.images = images
            self.start_img_ids = start_img_ids
            self.scene_img_list = [np.array(x, dtype=np.int64) for x in scene_img_list]

        load_or_build_cache(cache_file, _load, _build, self._write_cache,
                            name="OmniObject3D_H5")

    def _write_cache(self, tmp):
        vlen_i64 = h5py.vlen_dtype(np.dtype("int64"))
        str_dt = h5py.string_dtype(encoding="utf-8")
        with h5py.File(tmp, "w") as hf:
            hf.create_dataset("scenes", data=np.array(self.scenes, dtype=object),
                              dtype=str_dt, compression="lzf", chunks=True)
            hf.create_dataset("sceneids", data=self.sceneids, compression="lzf", chunks=True)
            hf.create_dataset("images", data=np.array(self.images, dtype=object),
                              dtype=str_dt, compression="lzf", chunks=True)
            hf.create_dataset("start_img_ids_scenes",
                              data=np.array([s for s, _ in self.start_img_ids], dtype=object),
                              dtype=str_dt, compression="lzf", chunks=True)
            hf.create_dataset("start_img_ids_ids",
                              data=np.array([i for _, i in self.start_img_ids], dtype=np.int64),
                              compression="lzf", chunks=True)
            ds = hf.create_dataset("scene_img_list", (len(self.scene_img_list),), dtype=vlen_i64)
            for i, arr in enumerate(self.scene_img_list):
                ds[i] = arr

    def __len__(self):
        return len(self.start_img_ids)

    def get_image_num(self):
        return len(self.images)

    def _get_h5_for_scene(self, scene_id):
        if self._h5_cache is None:
            self._h5_cache = H5FileCache(max_open=8, libver="latest", swmr=False)
        return self._h5_cache.get(osp.join(self.ROOT, self.scenes[scene_id] + ".h5"))

    def _local_index(self, view_global_id, scene_id):
        return int(view_global_id) - int(self.scene_img_list[scene_id][0])

    def _load_pose(self, view_idx):
        scene_id = self.sceneids[view_idx]
        f = self._get_h5_for_scene(scene_id)
        return f["poses"][self._local_index(view_idx, scene_id)].astype(np.float32)

    def _fetch_views(self, idx, resolution, rng, num_views):
        scene, start_id = self.start_img_ids[idx]
        all_image_ids = self.scene_img_list[self.sceneids[start_id]]
        scene_id = int(self.sceneids[start_id])
        local_ids = self._sample_h5_streaming_covis(
            self.scenes[scene_id] + ".h5",
            num_views,
            rng,
            anchor_local=self._local_index(start_id, scene_id),
        )
        image_idxs = (
            np.asarray(local_ids, dtype=np.int64)
            + int(all_image_ids[0])
        )

        # One backdrop colour for the whole multi-view group (see _h5_bg).
        bg_color = sample_object_background(rng)

        views = []
        for view_idx in image_idxs:
            view_idx = int(view_idx)
            scene_id = self.sceneids[view_idx]
            scene_rel = self.scenes[scene_id]
            scene_dir = osp.join(self.ROOT, scene_rel)
            f = self._get_h5_for_scene(scene_id)
            li = self._local_index(view_idx, scene_id)

            rgb_image, depthmap, normal = read_frame(f, li)
            # replace the fixed (near-white, ~92% of frame) render backdrop with
            # the per-sample random fill (bg mask = depth<=0) so the model doesn't
            # learn "object on constant white" -> better generalisation.
            rgb_image = apply_object_background(rgb_image, depthmap, bg_color)
            intrinsics = f["intrinsics"][li].astype(np.float32)
            camera_pose = f["poses"][li].astype(np.float32)

            basename = self.images[view_idx]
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
                    dataset="OmniObject3D",
                    label=scene_rel + "_" + basename,
                    instance=osp.join(scene_dir, "rgb", basename + ".png"),
                    is_metric=self.is_metric,
                    is_video=False,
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
