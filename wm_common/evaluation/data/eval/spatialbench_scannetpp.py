"""SpatialBench ScanNet++ eval loader for dataset_viz.

ScanNet++ differs from every other SB dataset in one important way:

* Images on disk are the RAW distorted originals (meta.image_state ==
  'distorted_original'), while depth is already rectified. SB
  `ScannetppReader._postprocess` therefore runs cv2.remap on RGB using
  ``K_distorted + distortion_coeffs -> K_rect`` so RGB lands in the same
  pinhole space that the shared K (``intrinsic.npy``) and the depth
  already live in.

We reuse SpatialBenchCommon for scene listing / density filter / scene_dir
resolution / gt-pose normalisation, but override `_fetch_views` so we can
inject the per-scene undistortion remap. All other spatialbench_* loaders
are unaffected because this class overrides only its own method.
"""

import os.path as osp

import cv2
import numpy as np

from wm_common.evaluation.data.eval.spatialbench_common import SpatialBenchCommon
from wm_common.evaluation.data.eval.spatialbench_io import (
    _prepare_scene_paths_sb,
    _read_frame_sb,
)


class SpatialBenchScannetpp(SpatialBenchCommon):
    SOURCE_DATASET = "scannetpp"
    Z_FAR = 10.0  # matches SB ScannetppReader.DEFAULT_Z_FAR
    DATASET_LABEL = "scannetpp"
    # Scene index auto-resolved via SpatialBenchCommon:
    #   spatialbench_scene_indices/scannetpp_scenes.json

    # Note: SpatialBench BaseReader excludes K_distorted.npy /
    # distortion_coeffs.npy from per_frame intrinsics discovery, and ScanNet++
    # uses ``intrinsic_mode == "shared"`` anyway (K_rect = intrinsic.npy). Our
    # `_prepare_scene_paths_sb` inherits SB's exclusion list via
    # ``_NON_FRAME_INTRINSIC_FILES``, so nothing extra is required there.

    # ------------------------------------------------------------------ helpers
    def _get_undistort_maps(self, scene_dir, image_size):
        """Cache cv2.initUndistortRectifyMap results (per scene)."""
        cache = getattr(self, "_undistort_cache", None)
        if cache is None:
            self._undistort_cache = cache = {}
        key = (scene_dir, image_size)
        if key in cache:
            return cache[key]

        intr_dir = osp.join(scene_dir, "intrinsics")
        K_d = np.load(osp.join(intr_dir, "K_distorted.npy")).astype(np.float32)
        dist = np.load(osp.join(intr_dir, "distortion_coeffs.npy")).astype(np.float32)
        K_rect = np.load(osp.join(intr_dir, "intrinsic.npy")).astype(np.float32)
        W, H = image_size
        map1, map2 = cv2.initUndistortRectifyMap(
            K_d, dist, None, K_rect, (W, H), cv2.CV_16SC2
        )
        cache[key] = (map1, map2)
        return map1, map2

    def _maybe_undistort_rgb(self, rgb_np, scene_dir, meta):
        """Apply ScanNet++ undistortion if meta signals raw distorted RGB.

        rgb_np is (H, W, 3) uint8 (as returned by `_read_frame_sb`, which uses
        `imread_cv2`). Returns rgb_np unchanged when the scene stores
        already-rectified images.
        """
        if meta.get("image_state") != "distorted_original":
            return rgb_np
        H, W = rgb_np.shape[:2]
        map1, map2 = self._get_undistort_maps(scene_dir, (W, H))
        return cv2.remap(
            rgb_np, map1, map2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
        )

    # ------------------------------------------------------------------ core
    def _fetch_views(self, idx, resolution, rng: np.random.Generator, *args, **kwargs):
        scene = self.scenes[idx]
        scene_id = scene["scene_id"]
        scene_dir = self._scene_dir(scene)

        (
            rgb_paths,
            depth_paths,
            pose_paths,
            shared_K,
            per_frame_K_paths,
            depth_mask_paths,
            aliasing_mask_paths,
            sky_mask_paths,
            conf_mask_paths,
            meta,
            depth_format,
            has_depth,
            has_pose,
            flip_by_basename,
        ) = _prepare_scene_paths_sb(scene_dir)
        assert rgb_paths, f"No images in {scene_dir}/images"

        N = len(rgb_paths)
        views = []
        for i in range(N):
            rgb, depth, K, c2w, impath = _read_frame_sb(
                i,
                rgb_paths,
                depth_paths,
                pose_paths,
                shared_K,
                per_frame_K_paths,
                depth_mask_paths,
                aliasing_mask_paths,
                sky_mask_paths,
                conf_mask_paths,
                meta,
                depth_format,
                has_depth,
                has_pose,
                z_far=self.Z_FAR,
                conf_threshold=self.CONF_THRESHOLD,
                use_depth_masks=self.USE_DEPTH_MASKS,
                use_aliasing_masks=self.USE_ALIASING_MASKS,
                flip_by_basename=flip_by_basename,
            )

            # ScanNet++ specific: undistort RGB into K_rect space so RGB /
            # depth / K all live in the same pinhole frame before crop+resize.
            rgb = self._maybe_undistort_rgb(rgb, scene_dir, meta)

            rgb, depth, K = self._apply_crop_and_resize(
                rgb,
                depth,
                K,
                resolution,
                rng=rng,
                info=impath,
                depth2normal=False,
            )

            views.append(
                dict(
                    img=rgb,
                    depthmap=depth,
                    camera_poses=c2w,
                    camera_intrs=K,
                    dataset=self.DATASET_LABEL,
                    label=osp.join(scene_id, osp.basename(impath)),
                    instance=impath,
                    nvs_sample=False,
                    scale_norm=False,
                    cam_align=True,
                )
            )

        return views
