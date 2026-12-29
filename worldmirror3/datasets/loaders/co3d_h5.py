"""CO3D v2 and WildRGBD use the same per-object H5 layout and view selection."""
from collections import deque
import json
import os.path as osp
import pickle

import hdf5plugin  # noqa: F401
import numpy as np

from wm_common.data.storage.frames import read_frame
from worldmirror3.datasets.common.io_utils import load_or_build_cache
from worldmirror3.datasets.common.multiview_dataset import MultiViewDataset
from ._base.named_frames import NamedFrames


class Co3d_H5_Multi(NamedFrames, MultiViewDataset):
    cache_name = "co3d"
    dataset_label = "Co3d_v2"
    is_metric = False
    excluded = ()
    image_pattern = "images/frame{:06d}.jpg"
    frame_key = int
    _DEFAULT_VIDEO_PROB = 1.0

    def __init__(self, mask_bg="rand", *args, ROOT, video=False, max_interval=5, nvs_sample=True, edge_mask_rtol=0.01, video_prob=None, fix_interval_prob=None, block_shuffle=None, **kwargs):
        self.ROOT = ROOT
        self.video = video
        self.max_interval = max_interval
        self.nvs_sample = nvs_sample
        self.edge_mask_rtol = float(edge_mask_rtol)
        self.video_prob = video_prob if video_prob is not None else (1.0 if self.video else 0.5)
        self.fix_interval_prob = fix_interval_prob if fix_interval_prob is not None else (0.9 if self.video else 0.5)
        self.block_shuffle = block_shuffle if block_shuffle is not None else -1
        super().__init__(*args, **kwargs)
        assert mask_bg in (True, False, "rand")
        self.mask_bg = mask_bg
        self.dataset = self.dataset_label

        cache_file = osp.join(
            self.ROOT, f"cached_metadata_{self.cache_name}_{self.split}_{self.num_views}views.pkl"
        )

        def _load(path):
            with open(path, "rb") as f:
                cache_data = pickle.load(f)
            if not (
                cache_data.get("num_views") == self.num_views
                and cache_data.get("allow_repeat") == self.allow_repeat
                and cache_data.get("split") == self.split
            ):
                # Stale cache from a different config: force rebuild.
                raise ValueError("Cache config mismatch")
            self.scenes = cache_data["scenes"]
            self.scene_list = cache_data["scene_list"]
            self.cut_off = cache_data["cut_off"]
            self.all_ref_imgs = cache_data["all_ref_imgs"]
            self.invalidate = cache_data["invalidate"]
            self.invalid_scenes = cache_data["invalid_scenes"]

        def _build():
            # load all scenes
            with open(osp.join(self.ROOT, f"selected_seqs_{self.split}.json"), "r") as f:
                self.scenes = json.load(f)
                self.scenes = {k: v for k, v in self.scenes.items() if len(v) > 0}
                self.scenes = {
                    (k, k2): v2 for k, v in self.scenes.items() for k2, v2 in v.items()
                }
            for scene in self.excluded:
                self.scenes.pop(scene, None)
            cut_off = (
                self.num_views if not self.allow_repeat else max(self.num_views // 3, 3)
            )
            self.cut_off = cut_off
            # drop scenes with insufficient images
            self.scenes = {
                k: v for k, v in self.scenes.items() if len(v) >= self.cut_off
            }
            self.scene_list = list(self.scenes.keys())
            self.all_ref_imgs = [
                (key, value)
                for key, values in self.scenes.items()
                for value in values[: len(values) - cut_off + 1]
            ]
            self.invalidate = {scene: {} for scene in self.scene_list}
            self.invalid_scenes = {scene: False for scene in self.scene_list}

        def _save(tmp_path):
            with open(tmp_path, "wb") as f:
                pickle.dump(
                    {
                        "num_views": self.num_views,
                        "allow_repeat": self.allow_repeat,
                        "split": self.split,
                        "scenes": self.scenes,
                        "scene_list": self.scene_list,
                        "cut_off": self.cut_off,
                        "all_ref_imgs": self.all_ref_imgs,
                        "invalidate": self.invalidate,
                        "invalid_scenes": self.invalid_scenes,
                    },
                    f,
                )

        load_or_build_cache(cache_file, _load, _build, _save, name=self.dataset_label)
        self._filter_to_packed_co3d()

    def __len__(self):
        return len(self.all_ref_imgs)

    def _filter_to_packed_co3d(self):
        """co3d / wildrgbd: scenes is {(obj,instance): view_idx_list}; scene_list is
        [(obj,instance)]; all_ref_imgs is [((obj,instance), ref_idx)]. Drop scenes
        whose {ROOT}/{obj}/{instance}.h5 is absent."""
        def present(key):
            obj, inst = key
            return osp.exists(osp.join(self.ROOT, obj, inst + ".h5"))
        original_count = len(self.scene_list)
        keep = [k for k in self.scene_list if present(k)]
        if len(keep) == len(self.scene_list):
            return  # fully packed -> no change (bit-identical to source)
        keepset = set(keep)
        self.scene_list = keep
        self.scenes = {k: v for k, v in self.scenes.items() if k in keepset}
        self.all_ref_imgs = [(k, r) for (k, r) in self.all_ref_imgs if k in keepset]
        self.invalidate = {k: self.invalidate[k] for k in keepset if k in self.invalidate}
        self.invalid_scenes = {k: self.invalid_scenes.get(k, False) for k in keepset}
        print(f"[H5 partial-pack] kept {len(keep)} packed scenes "
              f"(of {original_count}); {len(self.all_ref_imgs)} ref imgs", flush=True)

    def _fetch_views(self, idx, resolution, rng, num_views):
        for _ in range(8):
            scene_info, ref_img_idx = self.all_ref_imgs[idx]
            if self.invalid_scenes[scene_info]:
                idx = rng.integers(low=0, high=len(self.all_ref_imgs))
                continue

            obj, instance = scene_info

            image_pool = self.scenes[obj, instance]
            if len(image_pool) < self.cut_off:
                self.invalid_scenes[scene_info] = True
                continue

            imgs_idxs, ordered_video = self.extract_view_sequence(
                num_views, ref_img_idx, image_pool, rng,
                max_interval=self.max_interval,
                video_prob=self.video_prob,
                fix_interval_prob=self.fix_interval_prob,
                block_shuffle=self.resolve_block_shuffle(self.block_shuffle),
            )

            if resolution not in self.invalidate[obj, instance]:
                self.invalidate[obj, instance][resolution] = [
                    False for _ in range(len(image_pool))
                ]
            mask_bg = (self.mask_bg == True) or (
                self.mask_bg == "rand" and rng.choice(2, p=[0.9, 0.1])
            )
            views = []
            imgs_idxs = deque(imgs_idxs)

            f = self._get_h5(osp.join(obj, instance))
            fmap = self._frame_map(osp.join(obj, instance), f)

            while len(imgs_idxs) > 0:
                if (
                    len(image_pool) - sum(self.invalidate[obj, instance][resolution])
                    < self.cut_off
                ):
                    self.invalid_scenes[scene_info] = True
                    break

                im_idx = imgs_idxs.popleft()
                if self.invalidate[obj, instance][resolution][im_idx]:
                    ordered_video = False
                    random_direction = 2 * rng.choice(2) - 1
                    for offset in range(1, len(image_pool)):
                        tentative_im_idx = (im_idx + (random_direction * offset)) % len(
                            image_pool
                        )
                        if not self.invalidate[obj, instance][resolution][
                            tentative_im_idx
                        ]:
                            im_idx = tentative_im_idx
                            break
                view_idx = image_pool[im_idx]
                li = fmap[int(view_idx)]

                camera_pose = f["poses"][li].astype(np.float32)
                intrinsics = f["intrinsics"][li].astype(np.float32)

                rgb_image, depthmap, normal, maskmap = read_frame(
                    f, li, mask_name="obj_mask")
                depthmap = depthmap.astype(np.float32)
                impath = osp.join(self.ROOT, obj, instance, self.image_pattern.format(int(view_idx)))

                # depth stored already scaled + edge-masked by the packer.
                if not self.normal_enhancement:
                    normal = None
                if self.normal_enhancement and mask_bg and maskmap is not None:
                    depthmap = depthmap * (maskmap > 0)

                rgb_image, depthmap, intrinsics, normal = self._apply_crop_and_resize(
                    rgb_image, depthmap, intrinsics, resolution, rng=rng,
                    info=impath, normalmap=normal,
                )
                num_valid = (depthmap > 0.0).sum()
                if num_valid == 0:
                    self.invalidate[obj, instance][resolution][im_idx] = True
                    imgs_idxs.append(im_idx)
                    continue

                views.append(
                    dict(
                        img=rgb_image,
                        depthmap=depthmap,
                        normals=normal,
                        camera_poses=camera_pose,
                        camera_intrs=intrinsics,
                        dataset=self.dataset_label,
                        label=osp.join(obj, instance),
                        instance=impath,
                        is_metric=self.is_metric,
                        is_video=ordered_video,
                        nvs_sample=self.nvs_sample,
                        scale_norm=True,
                        cam_align=True,
                    )
                )

            if len(views) == num_views and (
                num_views == 1 or len({view["instance"] for view in views}) > 1
            ):
                return views
        raise RuntimeError(f"No usable {num_views}-view sequence in {type(self).__name__}")
