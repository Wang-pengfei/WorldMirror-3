"""H5-backed ARKitScenes multi-view loader (variable resolution across scenes).

Drop-in replacement for ``worldmirror3.datasets.loaders._base.arkitscenes.ARKitScenes_Multi``
when scenes have been packed by the native H5 packer.

ARKitScenes uses a GLOBAL cross-scene image pool. This loader SUBCLASSES the
source so __init__/_load_data rebuild scenes/sceneids/id_ranges/images/
intrinsics/trajectories/groups from the SAME cached_metadata_arkitscenes_{split}.h5
(copied into the H5 root by the packer). View selection per idx is therefore
bit-identical. Only the per-frame rgb/depth/normal reads are redirected to the
per-scene H5; intrinsics/poses come from the in-memory cache (unchanged).

One H5 per scene at "{ROOT}/{scene}.h5", keyed by basename (== images entry).
Schema: variable-resolution (rgb JPEG-95 vlen, depth f16 vlen + hw [/1000 metres],
normal f16 vlen [moge]). is_metric=True. Runtime: depth_enhancement=False,
normal_enhancement (moge).
"""
import os.path as osp

import hdf5plugin  # noqa: F401
import numpy as np

from wm_common.data.storage.frames import read_frame
from worldmirror3.datasets.loaders._base.arkitscenes import ARKitScenes_Multi
from ._base.named_frames import NamedFrames


class ARKitScenes_H5_Multi(NamedFrames, ARKitScenes_Multi):
    """H5-backed ARKitScenes. Drop-in replacement for ARKitScenes_Multi."""

    _DEFAULT_VIDEO_PROB = 1.0  # video=True case; else 0.8 (see __init__)

    def __init__(self, *args, video_prob=None, block_shuffle=None,
                 fix_interval_prob=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.video_prob = video_prob if video_prob is not None else (1.0 if self.video else 0.8)
        self.block_shuffle = block_shuffle if block_shuffle is not None else 16
        self.fix_interval_prob = fix_interval_prob if fix_interval_prob is not None else (0.9 if self.video else 0.5)

    def _fetch_views(self, idx, resolution, rng, num_views):
        if rng.choice([True, False]):
            # `idx` is a GROUP index (see __len__), but id_ranges is indexed by
            # global IMAGE index. Anchor on the group's first image to fetch the
            # correct scene's frame range -- indexing id_ranges[idx] directly
            # would land in a DIFFERENT scene (cross-scene fallback bug).
            anchor_img = int(self.groups[idx][0])
            image_idxs = np.arange(self.id_ranges[anchor_img][0], self.id_ranges[anchor_img][1])
            cut_off = num_views if not self.allow_repeat else max(num_views // 3, 3)
            start_image_idxs = image_idxs[: len(image_idxs) - cut_off + 1]
            start_id = rng.choice(start_image_idxs)
            pos, ordered_video = self.extract_view_sequence(
                num_views, start_id, image_idxs.tolist(), rng,
                max_interval=self.max_interval,
                video_prob=self.video_prob,
                fix_interval_prob=self.fix_interval_prob,
                block_shuffle=self.resolve_block_shuffle(self.block_shuffle),
            )
            image_idxs = np.array(image_idxs)[pos]
        else:
            ordered_video = False
            image_idxs = self.groups[idx]
            image_idxs = rng.permutation(image_idxs)
            if len(image_idxs) > num_views:
                image_idxs = image_idxs[:num_views]
            else:
                if rng.random() < 0.8:
                    image_idxs = rng.choice(image_idxs, size=num_views, replace=True)
                else:
                    repeat_num = num_views // len(image_idxs) + 1
                    image_idxs = np.tile(image_idxs, repeat_num)[:num_views]

        views = []
        for v, view_idx in enumerate(image_idxs):
            scene_id = self.sceneids[view_idx]
            scene = self.scenes[scene_id]
            scene_dir = osp.join(self.ROOT, self.split, scene)

            intrinsics = self.intrinsics[view_idx]
            camera_pose = self.trajectories[view_idx]
            basename = self.images[view_idx]
            assert basename[:8] == scene, f"{basename}, {scene}"

            f = self._get_h5(scene)
            li = self._frame_map(scene, f)[basename]
            rgb_image, depthmap, normal = read_frame(f, li)
            depthmap = depthmap.astype(np.float32)
            if not self.normal_enhancement:
                normal = None
            depthmap = np.nan_to_num(depthmap, nan=0, posinf=0, neginf=0)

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
                    dataset="arkitscenes",
                    label=scene + "_" + basename,
                    instance=osp.join(scene_dir, "vga_wide", basename.replace(".png", ".jpg")),
                    is_metric=self.is_metric,
                    is_video=ordered_video,
                    nvs_sample=self.nvs_sample,
                    scale_norm=True,
                    cam_align=True,
                )
            )
        assert len(views) == num_views
        return views
