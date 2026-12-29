"""H5-backed IRS multi-view loader.

Drop-in replacement for ``IRS`` when scenes have been
packed by the native H5 packer.

IRS is CROSS-SCENE: img_names = [(scene, basename), ...] over ALL scenes;
__len__ = len(img_names); _fetch_views draws num_views RANDOMLY from the whole
pool (across scenes), identity camera pose. One H5 per scene; the loader
rebuilds the global img_names from packed scenes' frame_names and maps each
(scene, basename) to its scene H5.

Schema: h5_common standard (rgb JPEG-95, depth f16 (>200->0, metres), normal f16,
intrinsics f32, poses = eye(4)). is_metric=True. dataset="irs".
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


class IRS_H5(MultiViewDataset):
    """H5-backed IRS.  Drop-in replacement for IRS."""

    CACHE_VERSION = 1

    def __init__(self, *args, ROOT, nvs_sample=True, **kwargs):
        self.ROOT = ROOT
        self.video = False
        self.is_metric = True
        # IRS_H5 inherits MultiViewDataset directly (not a train/*.py base that
        # sets nvs_sample), so set it here — _fetch_views emits self.nvs_sample.
        self.nvs_sample = nvs_sample
        super().__init__(*args, **kwargs)
        self._load_data()
        self._h5_cache = None
        # (scene)->{basename: local_idx} maps, lazily built per worker
        self._frame_maps = {}

    def _cache_path(self):
        return osp.join(self.ROOT, f"cached_metadata_irs_h5_v{self.CACHE_VERSION}.pkl")

    def _scan_scenes(self):
        return sorted(
            f[:-3] for f in os.listdir(self.ROOT)
            if f.endswith(".h5") and not f.startswith("cached_metadata_")
        )

    def _load_data(self):
        cache_file = self._cache_path()
        if osp.exists(cache_file):
            print(f"[IRS_H5] Loading cached metadata from {cache_file}")
            with open(cache_file, "rb") as f:
                self.img_names = pickle.load(f)["img_names"]
            return

        img_names = []
        for scene in self._scan_scenes():
            h5p = osp.join(self.ROOT, scene + ".h5")
            try:
                with h5py.File(h5p, "r", locking=False) as f:
                    basenames = [x.decode("utf-8") if isinstance(x, bytes) else str(x)
                                 for x in f["frame_names"][:]]
            except Exception as e:
                print(f"[IRS_H5] skip {h5p}: {e}")
                continue
            img_names.extend([(scene, b) for b in basenames])

        self.img_names = img_names
        save_metadata_pickle(cache_file, {"img_names": img_names})

    def __len__(self):
        return len(self.img_names)

    def get_image_num(self):
        return len(self.img_names)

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
        # np.array of (scene,basename) tuples -> object array; mirror source choice
        chosen = new_rng.choice(np.array(self.img_names, dtype=object),
                                num_views, replace=False)

        views = []
        for pair in chosen:
            scene, img_name = pair[0], pair[1]
            f = self._get_h5(scene)
            li = self._frame_map(scene, f)[img_name]

            rgb_image, depthmap, normal = read_frame(f, li)
            intrinsics = f["intrinsics"][li].astype(np.float32)
            camera_pose = f["poses"][li].astype(np.float32)

            rgb_image, depthmap, intrinsics, normal = self._apply_crop_and_resize(
                rgb_image, depthmap, intrinsics, resolution, rng=rng, info=img_name,
                normalmap=normal,
            )

            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap.astype(np.float32),
                    normals=normal,
                    camera_poses=camera_pose.astype(np.float32),
                    camera_intrs=intrinsics.astype(np.float32),
                    dataset="irs",
                    label=img_name,
                    instance=osp.join(self.ROOT, scene, "rgb", f"{img_name}.png"),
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
