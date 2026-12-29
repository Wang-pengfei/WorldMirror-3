"""H5-backed BlendedMVS multi-view loader (variable resolution).

Drop-in replacement for ``worldmirror3.datasets.loaders._base.blendedmvs.BlendedMVS_Multi`` when
scenes have been packed by the native H5 packer.

BlendedMVS samples views via an ADJACENCY GRAPH (new_overlap.h5). This loader
SUBCLASSES the source so read_h5_file/_load_data rebuild data_dict / all_ref_imgs
/ adjacency lists / is_reachable_cache IDENTICALLY (new_overlap.h5 copied into the
H5 root). Invalid anchors are retried within a fixed budget.
Only per-frame reads come from the per-scene H5.

One H5 per scene at "{ROOT}/{scene}.h5", keyed by basename. Schema:
variable-resolution (rgb JPEG-95 vlen, depth f16 vlen + hw [.exr, edge-masked],
normal uint8 vlen [PRECOMPUTED depth2normal]). is_metric=False. BlendedMVS has no
MoGe; its training path estimates normals online from depth.
"""
import os.path as osp

import hdf5plugin  # noqa: F401
import numpy as np

from wm_common.data.storage.frames import read_frame
from worldmirror3.datasets.loaders._base.blendedmvs import BlendedMVS_Multi
from ._base.named_frames import NamedFrames


class BlendedMVS_H5_Multi(NamedFrames, BlendedMVS_Multi):
    """H5-backed BlendedMVS. Drop-in replacement for BlendedMVS_Multi."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._reachability_view_counts = {}

    def _fetch_views(self, idx, resolution, rng, num_views):
        scene_info, ref_img_idx = self.all_ref_imgs[idx]
        ordered_video = self.video
        # A graph that cannot provide a long sequence may still be valid for
        # a shorter dynamic batch. Never permanently blacklist such a scene.
        for _ in range(100):
            basenames = self.data_dict[scene_info]["basenames"]
            if self.video:
                imgs_idxs = self._get_sequential_indices(basenames, ref_img_idx, num_views, rng)
                if imgs_idxs is not None:
                    break
            else:
                cache = self.is_reachable_cache[scene_info]
                if self._reachability_view_counts.get(scene_info) != num_views:
                    cache.clear()
                    self._reachability_view_counts[scene_info] = num_views
                allow_repeat = self.allow_repeat and num_views > 2
                needed = max(num_views // 5, 3) if allow_repeat else num_views
                if len(basenames) - sum(not v for v in cache.values()) >= needed:
                    imgs_idxs = self.generate_sequence(
                        scene_info, self.data_dict[scene_info]["score_matrix"],
                        num_views, ref_img_idx, rng, allow_repeat,
                    )
                    if imgs_idxs is not None:
                        break
                    random_direction = 2 * rng.choice(2) - 1
                    for offset in range(1, len(basenames)):
                        candidate = (ref_img_idx + random_direction * offset) % len(basenames)
                        if cache.get(candidate, True):
                            ref_img_idx = candidate
                            break
                    continue
            idx = rng.integers(low=0, high=len(self.all_ref_imgs))
            scene_info, ref_img_idx = self.all_ref_imgs[idx]
        else:
            raise RuntimeError(f"Cannot find a connected BlendedMVS sequence of {num_views} views")

        scene = scene_info
        f = self._get_h5(scene)
        fmap = self._frame_map(scene, f)
        scene_dir = osp.join(self.ROOT, scene)

        views = []
        for view_idx in imgs_idxs:
            impath = basenames[view_idx].decode("utf-8") if isinstance(basenames[view_idx], bytes) else str(basenames[view_idx])
            li = fmap[impath]
            image, depthmap, _stored_normal = read_frame(f, li)
            depthmap = np.nan_to_num(depthmap.astype(np.float32), nan=0, posinf=0, neginf=0)
            intrinsics = f["intrinsics"][li].astype(np.float32)
            camera_pose = f["poses"][li].astype(np.float32)

            # Use the shared online depth-normal estimator for this loader.
            image, depthmap, intrinsics, normal = self._apply_crop_and_resize(
                image, depthmap, intrinsics, resolution, rng,
                info=(scene_dir, impath),
            )

            views.append(
                dict(
                    img=image,
                    depthmap=depthmap,
                    normals=normal,
                    camera_poses=camera_pose,
                    camera_intrs=intrinsics,
                    dataset="BlendedMVS",
                    label=osp.relpath(scene_dir, self.ROOT),
                    is_metric=self.is_metric,
                    is_video=ordered_video,
                    instance=osp.join(scene_dir, impath + ".jpg"),
                    nvs_sample=self.nvs_sample,
                    scale_norm=True,
                    cam_align=True,
                )
            )
        assert len(views) == num_views
        return views
