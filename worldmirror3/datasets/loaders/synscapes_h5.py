"""H5-backed SynScapes multi-view loader.

Drop-in replacement for ``SynScapes`` when packed
by the native H5 packer into a SINGLE H5
({ROOT}/synscapes.h5). Single-scene, identity pose, flat frame pool;
_fetch_views draws num_views randomly (matches source).

Schema: h5_common standard (rgb JPEG-95, depth f16 (sky=-1, >200->0, metres),
normal f16, intrinsics f32, poses=eye(4)). is_metric=True. dataset="synscapes".
"""
import os.path as osp

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
from wm_common.data.storage.frames import read_frame

from worldmirror3.datasets.common.multiview_dataset import MultiViewDataset


class SynScapes_H5(MultiViewDataset):
    """H5-backed SynScapes.  Drop-in replacement for SynScapes."""

    def __init__(self, *args, ROOT, nvs_sample=True, **kwargs):
        self.ROOT = ROOT
        self.video = False
        self.is_metric = True
        self.nvs_sample = nvs_sample
        super().__init__(*args, **kwargs)
        self._h5_path = osp.join(ROOT, "synscapes.h5")
        with h5py.File(self._h5_path, "r", locking=False) as f:
            self.img_names = [x.decode("utf-8") if isinstance(x, bytes) else str(x)
                              for x in f["frame_names"][:]]
        self._name_to_idx = {n: i for i, n in enumerate(self.img_names)}
        self._h5 = None

    def __len__(self):
        return len(self.img_names)

    def get_image_num(self):
        return len(self.img_names)

    def _get_h5(self):
        if self._h5 is None:
            self._h5 = h5py.File(self._h5_path, "r", locking=False)
        return self._h5

    def _fetch_views(self, idx, resolution, rng, num_views):
        new_seed = rng.integers(0, 2**32) + idx
        new_rng = np.random.default_rng(new_seed)
        img_names = new_rng.choice(self.img_names, num_views, replace=False)

        f = self._get_h5()
        views = []
        for img_name in img_names:
            li = self._name_to_idx[img_name]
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
                    dataset="synscapes",
                    label=img_name,
                    instance=osp.join(self.ROOT, "rgb", f"{img_name}.png"),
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
            if getattr(self, "_h5", None) is not None:
                self._h5.close()
        except Exception:
            pass
