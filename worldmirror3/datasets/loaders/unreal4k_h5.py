"""H5-backed UnReal4K multi-view loader.

Drop-in replacement for ``UnReal4K_Multi`` when
units have been packed by ``python -m wm_common.datasets multiview unreal4k``.

Layout: one H5 per "{scene}/{mode}.h5" (mode in 0/1).
Schema: h5_common standard (rgb JPEG-95, depth f16 (sky=-1, metres), normal f16,
intrinsics/poses f32). poses are ALREADY converted to OpenCV at pack time
(R_conv @ cam2world), so the loader reads them back directly. is_metric=True.
__len__ is x10-inflated to match the source (idx //= 10 in _fetch_views).
"""
import os
import os.path as osp
import pickle

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
from wm_common.data.storage.frames import read_frame

from worldmirror3.datasets.common.io_utils import save_metadata_pickle
from worldmirror3.datasets.common.multiview_dataset import MultiViewDataset
from wm_common.data.storage.handles import H5FileCache
from worldmirror3.datasets.common.h5.streaming_covis_mixin import H5StreamingCovisMixin


class UnReal4K_H5_Multi(H5StreamingCovisMixin, MultiViewDataset):
    """H5-backed UnReal4K.  Drop-in replacement for UnReal4K_Multi."""

    CACHE_VERSION = 3
    MIN_COVIS_SCENE_VIEWS = 8

    def __init__(self, ROOT, video=False, max_interval=2, nvs_sample=True,
                 video_prob=None, block_shuffle=None, fix_interval_prob=None,
                 covis_dirname="covis_matrix", covis_min_score=0.1,
                 covis_score_power=2.0, covis_pad_repeat=True,
                 *args, **kwargs):
        self.ROOT = ROOT
        self.video = video
        self.max_interval = max_interval
        self.nvs_sample = nvs_sample
        self.is_metric = True
        super().__init__(*args, **kwargs)
        # Legacy temporal-order knobs are accepted but intentionally ignored:
        # H5 row order is not a reliable video trajectory.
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
        return osp.join(self.ROOT, f"cached_metadata_unreal4k_h5_v{self.CACHE_VERSION}{nv}.pkl")

    def _scan_units(self):
        """[(scene_rel, abs_h5)] — only the '0' camera of each stereo pair.
        0.h5 and 1.h5 are the left/right eye of a 0.2m-baseline stereo rig;
        their world-space point clouds are identical, so we keep only '0'."""
        scene_dirs = sorted(
            d for d in os.listdir(self.ROOT) if osp.isdir(osp.join(self.ROOT, d))
        )
        seq_rel = [
            f"{scene}/0"
            for scene in scene_dirs
            if osp.exists(osp.join(self.ROOT, scene, "0.h5"))
        ]
        return [(rel, osp.join(self.ROOT, rel + ".h5")) for rel in seq_rel]

    def _load_data(self):
        cache_file = self._cache_path()
        if osp.exists(cache_file):
            print(f"[UnReal4K_H5] Loading cached metadata from {cache_file}")
            with open(cache_file, "rb") as f:
                d = pickle.load(f)
            self.scenes = d["scenes"]; self.sceneids = d["sceneids"]
            self.images = d["images"]; self.start_img_ids = d["start_img_ids"]
            self.scene_img_list = d["scene_img_list"]
            return

        offset = 0
        scenes, sceneids, images, scene_img_list, start_img_ids = [], [], [], [], []
        j = 0
        for scene_rel, h5p in self._scan_units():
            try:
                with h5py.File(h5p, "r", locking=False) as f:
                    num_imgs = int(f.attrs["num_frames"])
                    frame_names = [
                        x.decode("utf-8") if isinstance(x, bytes) else str(x)
                        for x in f["frame_names"][:]
                    ]
            except Exception as e:
                print(f"[UnReal4K_H5] skip {h5p}: {e}")
                continue
            cut_off = self.MIN_COVIS_SCENE_VIEWS
            if num_imgs < cut_off:
                continue
            img_ids = list(np.arange(num_imgs) + offset)
            start_ids_ = img_ids[: num_imgs - cut_off + 1]
            scenes.append(scene_rel); scene_img_list.append(img_ids)
            sceneids.extend([j] * num_imgs); images.extend(frame_names)
            start_img_ids.extend(start_ids_); offset += num_imgs; j += 1

        self.scenes = scenes; self.sceneids = sceneids; self.images = images
        self.start_img_ids = start_img_ids; self.scene_img_list = scene_img_list
        save_metadata_pickle(cache_file, dict(
            scenes=scenes, sceneids=sceneids, images=images,
            start_img_ids=start_img_ids, scene_img_list=scene_img_list,
        ))

    def __len__(self):
        return len(self.start_img_ids) * 10

    def get_image_num(self):
        return len(self.images)

    def get_stats(self):
        return f"{len(self)//10} groups of views"

    def _get_h5(self, h5_path):
        if self._h5_cache is None:
            self._h5_cache = H5FileCache(max_open=8, libver="latest", swmr=False)
        return self._h5_cache.get(h5_path)

    def _local_index(self, view_global_id, scene_id):
        return int(view_global_id) - int(self.scene_img_list[scene_id][0])

    def _fetch_views(self, idx, resolution, rng, num_views):
        idx = idx // 10
        start_id = self.start_img_ids[idx]
        all_image_ids = self.scene_img_list[self.sceneids[start_id]]
        scene_id = int(self.sceneids[start_id])
        local_ids = self._sample_h5_streaming_covis(
            self.scenes[scene_id] + ".h5",
            num_views, rng,
            anchor_local=self._local_index(start_id, scene_id),
        )
        image_idxs = (
            np.asarray(local_ids, dtype=np.int64)
            + int(all_image_ids[0])
        )

        views = []
        for view_idx in image_idxs:
            scene_id = self.sceneids[view_idx]
            scene_rel = self.scenes[scene_id]
            f = self._get_h5(osp.join(self.ROOT, scene_rel + ".h5"))
            li = self._local_index(view_idx, scene_id)
            # source label/instance use the spliced original scene_dir
            scene_dir = "/".join(self.ROOT.split("/")[:3] + scene_rel.split("/"))

            image, depthmap, normal = read_frame(f, li)
            intrinsics = f["intrinsics"][li].astype(np.float32)
            camera_pose = f["poses"][li].astype(np.float32)   # already in OpenCV coordinates

            basename = self.images[view_idx]
            img_name = basename + "_rgb.png"
            image, depthmap, intrinsics, normal = self._apply_crop_and_resize(
                image, depthmap, intrinsics, resolution, rng,
                info=(scene_dir, img_name), normalmap=normal,
            )

            views.append(
                dict(
                    img=image,
                    depthmap=depthmap,
                    normals=normal,
                    camera_poses=camera_pose,
                    camera_intrs=intrinsics,
                    dataset="UnReal4K",
                    label=scene_dir,
                    is_metric=self.is_metric,
                    instance=osp.join(scene_dir, img_name),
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
