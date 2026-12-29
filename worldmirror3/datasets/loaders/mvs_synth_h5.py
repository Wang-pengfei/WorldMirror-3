"""H5-backed MVS-Synth multi-view loader.

Drop-in replacement for ``MVS_Synth_Multi`` when
scenes have been packed by the native H5 packer.

Layout: one H5 per scene "{scene}.h5".
Schema: h5_common standard (rgb JPEG-95, depth f16 (metres, sky already 0 in
source; no far-clip), normal f16, intrinsics/poses f32, normal_source="depth2normal").
is_metric=False.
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


class MVS_Synth_H5_Multi(MultiViewDataset):
    """H5-backed MVS-Synth.  Drop-in replacement for MVS_Synth_Multi."""

    CACHE_VERSION = 1
    _DEFAULT_VIDEO_PROB = 1.0

    def __init__(self, *args, ROOT, video=True, max_interval=2, nvs_sample=True,
                 video_prob=None, block_shuffle=None, fix_interval_prob=None,
                 **kwargs):
        self.ROOT = ROOT
        self.video = video
        self.is_metric = True   # depth+pose stored at /10 (real metres) by the packer
        self.max_interval = max_interval
        self.nvs_sample = nvs_sample
        super().__init__(*args, **kwargs)
        self.video_prob = video_prob if video_prob is not None else (1.0 if self.video else 0.5)
        self.block_shuffle = block_shuffle if block_shuffle is not None else -1
        self.fix_interval_prob = fix_interval_prob if fix_interval_prob is not None else (0.9 if self.video else 0.5)
        self._load_data()
        self._h5_cache = None

    def _cache_path(self):
        nv = f"_{self.num_views}views" + ("_repeat" if self.allow_repeat else "")
        return osp.join(self.ROOT, f"cached_metadata_mvs_synth_h5_v{self.CACHE_VERSION}{nv}.pkl")

    def _scan_scenes(self):
        return sorted(
            f[:-3] for f in os.listdir(self.ROOT)
            if f.endswith(".h5") and not f.startswith("cached_metadata_")
        )

    def _load_data(self):
        cache_file = self._cache_path()
        if osp.exists(cache_file):
            print(f"[MVS_Synth_H5] Loading cached metadata from {cache_file}")
            with open(cache_file, "rb") as f:
                d = pickle.load(f)
            self.scenes = d["scenes"]; self.sceneids = d["sceneids"]
            self.images = d["images"]; self.start_img_ids = d["start_img_ids"]
            self.scene_img_list = d["scene_img_list"]
            return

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
                print(f"[MVS_Synth_H5] skip {h5p}: {e}")
                continue
            cut_off = self.num_views if not self.allow_repeat else max(self.num_views // 3, 3)
            if num_imgs < cut_off:
                continue
            img_ids = list(np.arange(num_imgs) + offset)
            start_ids_ = img_ids[: num_imgs - cut_off + 1]
            scenes.append(scene); scene_img_list.append(img_ids)
            sceneids.extend([j] * num_imgs); images.extend(frame_names)
            start_img_ids.extend(start_ids_); offset += num_imgs; j += 1

        self.scenes = scenes; self.sceneids = sceneids; self.images = images
        self.start_img_ids = start_img_ids; self.scene_img_list = scene_img_list
        save_metadata_pickle(cache_file, dict(
            scenes=scenes, sceneids=sceneids, images=images,
            start_img_ids=start_img_ids, scene_img_list=scene_img_list,
        ))

    def __len__(self):
        return len(self.start_img_ids)

    def get_image_num(self):
        return len(self.images)

    def _get_h5(self, h5_path):
        if self._h5_cache is None:
            self._h5_cache = H5FileCache(max_open=8, libver="latest", swmr=False)
        return self._h5_cache.get(h5_path)

    def _local_index(self, view_global_id, scene_id):
        return int(view_global_id) - int(self.scene_img_list[scene_id][0])

    def _fetch_views(self, idx, resolution, rng, num_views):
        start_id = self.start_img_ids[idx]
        all_image_ids = self.scene_img_list[self.sceneids[start_id]]
        pos, ordered_video = self.extract_view_sequence(
            num_views, start_id, all_image_ids, rng,
            max_interval=self.max_interval,
            video_prob=self.video_prob,
            fix_interval_prob=self.fix_interval_prob,
            block_shuffle=self.resolve_block_shuffle(self.block_shuffle),
        )
        image_idxs = np.array(all_image_ids)[pos]

        views = []
        for view_idx in image_idxs:
            scene_id = self.sceneids[view_idx]
            scene = self.scenes[scene_id]
            scene_dir = osp.join(self.ROOT, scene)
            h5_path = scene_dir + ".h5"
            f = self._get_h5(h5_path)
            li = self._local_index(view_idx, scene_id)

            rgb_image, depthmap, normal = read_frame(f, li)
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
                    dataset="MVS_Synth",
                    label=scene + "_" + basename,
                    instance=osp.join(scene_dir, "rgb", basename + ".jpg"),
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
