"""H5-backed 3D Ken Burns multi-view loader.

Drop-in replacement for ``ThreeDKenBurns`` when
scenes have been packed by the native H5 packer.

Per-scene metadata (scenes/sceneids/images/img_ids); _fetch_views picks ONE
global frame and repeats it num_views times (identity pose). One H5 per scene.

Schema: h5_common standard (rgb JPEG-95, depth f16 (>20000->0 then /1000, metres),
normal f16, intrinsics f32, poses=eye(4)). is_metric=False. dataset="3DKenBurns".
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


class ThreeDKenBurns_H5(MultiViewDataset):
    """H5-backed 3D Ken Burns.  Drop-in replacement for ThreeDKenBurns."""

    CACHE_VERSION = 1

    def __init__(self, *args, ROOT, nvs_sample=True, **kwargs):
        self.ROOT = ROOT
        self.video = False
        self.nvs_sample = nvs_sample
        self.is_metric = True   # depth /1000 mm->m (matches source loader)
        super().__init__(*args, **kwargs)
        self._load_data()
        self._h5_cache = None
        self._frame_maps = {}

    def _cache_path(self):
        return osp.join(self.ROOT, f"cached_metadata_threedkb_h5_v{self.CACHE_VERSION}.pkl")

    def _scan_scenes(self):
        return sorted(
            f[:-3] for f in os.listdir(self.ROOT)
            if f.endswith(".h5") and not f.startswith("cached_metadata_")
        )

    def _load_data(self):
        cache_file = self._cache_path()
        if osp.exists(cache_file):
            print(f"[3DKenBurns_H5] Loading cached metadata from {cache_file}")
            with open(cache_file, "rb") as fh:
                d = pickle.load(fh)
            self.scenes = d["scenes"]; self.sceneids = d["sceneids"]
            self.images = d["images"]; self.img_ids = d["img_ids"]
            return

        offset = 0
        scenes, sceneids, images, img_ids = [], [], [], []
        j = 0
        for scene in self._scan_scenes():
            h5p = osp.join(self.ROOT, scene + ".h5")
            try:
                with h5py.File(h5p, "r", locking=False) as f:
                    basenames = [x.decode("utf-8") if isinstance(x, bytes) else str(x)
                                 for x in f["frame_names"][:]]
            except Exception as e:
                print(f"[3DKenBurns_H5] skip {h5p}: {e}")
                continue
            num_imgs = len(basenames)
            img_ids.extend(list(np.arange(num_imgs) + offset))
            sceneids.extend([j] * num_imgs)
            images.extend(basenames)
            scenes.append(scene)
            offset += num_imgs; j += 1

        self.scenes = scenes
        self.sceneids = np.array(sceneids, dtype=np.int64)
        self.images = images
        self.img_ids = np.array(img_ids, dtype=np.int64)
        save_metadata_pickle(cache_file, dict(
            scenes=self.scenes, sceneids=self.sceneids,
            images=self.images, img_ids=self.img_ids,
        ))

    def __len__(self):
        return len(self.img_ids)

    def get_image_num(self):
        return len(self.images)

    def _get_h5(self, scene):
        if self._h5_cache is None:
            self._h5_cache = H5FileCache(max_open=8, libver="latest", swmr=False)
        return self._h5_cache.get(osp.join(self.ROOT, scene + ".h5"))

    def _frame_map(self, scene, f):
        if scene not in self._frame_maps:
            names = [x.decode("utf-8") if isinstance(x, bytes) else str(x)
                     for x in f["frame_names"][:]]
            self._frame_maps[scene] = {n: i for i, n in enumerate(names)}
        return self._frame_maps[scene]

    def _fetch_views(self, idx, resolution, rng, num_views):
        new_seed = rng.integers(0, 2**32) + idx
        new_rng = np.random.default_rng(new_seed)
        single_idx = new_rng.choice(self.img_ids)
        image_idxs = [single_idx] * num_views

        views = []
        for view_idx in image_idxs:
            scene_id = self.sceneids[view_idx]
            scene = self.scenes[scene_id]
            scene_dir = osp.join(self.ROOT, scene)
            basename = self.images[view_idx]
            f = self._get_h5(scene)
            li = self._frame_map(scene, f)[basename]

            rgb_image, depthmap, normal = read_frame(f, li)
            intrinsics = f["intrinsics"][li].astype(np.float32)
            camera_pose = f["poses"][li].astype(np.float32)

            rgb_image, depthmap, intrinsics, normal = self._apply_crop_and_resize(
                rgb_image, depthmap, intrinsics, resolution, rng=rng, info=int(view_idx),
                normalmap=normal,
            )

            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap.astype(np.float32),
                    normals=normal,
                    camera_poses=camera_pose.astype(np.float32),
                    camera_intrs=intrinsics.astype(np.float32),
                    dataset="3DKenBurns",
                    label=scene + "_" + basename,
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
