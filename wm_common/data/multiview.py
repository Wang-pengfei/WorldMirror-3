"""Native multiview transforms. Source adapters provide _fetch_views and view selection."""
import cv2
import numpy as np
import PIL.Image
import torch

from wm_common.utils import cropping
from .image import ToTensor
from .projection import depthmap_to_absolute_camera_coordinates


class MultiViewTransforms:
    """Preserve native RNG order, including crop draws inside each source adapter."""

    def apply_pointcloud_normalization(
        self, views, norm_mode="avg_dis", num_frames=None, reference_views=None
    ):
        """Apply one scene scale to points, depths and camera translations.

        The default factor is the mean distance of all valid points from the
        aligned origin. A prefix > 1 restricts estimation, not application.
        Reduce per view to avoid concatenating full-resolution point clouds.
        """
        if not views:
            return views
        if num_frames is None:
            num_frames = self.scale_norm_num_frames
        norm_views = reference_views or (views[:num_frames] if num_frames > 1 else views)
        statistic, distance = norm_mode.split("_")
        if statistic not in ("avg", "median") or distance not in ("dis", "log1p", "warp-log1p"):
            raise ValueError(f"Unsupported normalization mode: {norm_mode}")

        total = 0.0
        count = 0
        chunks = []
        for view in norm_views:
            distances = np.linalg.norm(view["pts3d"], axis=-1)
            valid = np.isfinite(distances)
            if "sparse_pts_cam" not in view:
                valid &= view["valid_mask"]
            distances = distances[valid]
            if distance != "dis":
                distances = np.log1p(distances)
            count += distances.size
            if statistic == "avg":
                total += distances.sum(dtype=np.float64)
            else:
                chunks.append(distances)

        if count == 0:
            # Reject before collating so one invalid scene cannot zero a whole batch.
            raise ValueError("No usable scale in the selected frames")
        value = total / count if statistic == "avg" else np.median(np.concatenate(chunks))
        # Production accumulates and divides in float64, rounding only the
        # resulting geometry to the input dtype.
        factor = np.float64(max(value, 1e-8))
        for view in views:
            # A loader may have padded a sequence with shallow copies.
            for key in ("pts3d", "depthmap", "sparse_pts_cam"):
                if key in view:
                    view[key] = np.divide(view[key], factor, out=np.empty_like(view[key]))
            pose = view["camera_poses"].copy()
            pose[:3, 3] /= factor
            view["camera_poses"] = pose
            view["norm_factor"] = factor
            view.setdefault("bad_case", False)
        return views

    def _load_sample(self, idx, resolution, num_views, source_views):
        if self.seed is not None:
            self._rng = np.random.default_rng(self.seed + idx)
        elif not hasattr(self, "_rng"):
            self._rng = np.random.default_rng(torch.randint(0, 2**32, (1,)).item())
        rng = self._rng
        self.viewsampler.rng = rng

        # Loaders crop *inside* _fetch_views. Draw once before dispatch, with
        # no extra Bernoulli draw at either endpoint (including bool configs).
        self._seq_aug_crop_enabled = bool(self.aug_crop) and (
            self.seq_aug_crop == 1.0 or (self.seq_aug_crop > 0 and rng.random() < self.seq_aug_crop)
        )
        self.delta_target_resolution = None
        if self._seq_aug_crop_enabled:
            if self.aug_crop > 1:
                self.delta_target_resolution = rng.integers(0, self.aug_crop)
            else:
                ratio = rng.random() * (1.0 / self.aug_crop - 1.0)
                self.delta_target_resolution = (np.asarray(resolution) * ratio).astype(int)

        prob = self.get_depth_enhancement_probability()
        depth_enabled, normal_enabled = self.depth_enhancement, self.normal_enhancement
        closed = (depth_enabled or normal_enabled) and prob < 1 and rng.random() >= prob and num_views > 1
        if closed:
            self.depth_enhancement = self.normal_enhancement = False
        try:
            views = self._fetch_views(idx, resolution, rng, num_views)
        finally:
            self.depth_enhancement, self.normal_enhancement = depth_enabled, normal_enabled

        if self._tiered_sampling_mode is not None:
            views = self._normalize_repeated_views(views, num_views)
        if not views or len(views) != num_views:
            raise RuntimeError(f"{type(self).__name__} failed to load {num_views} views at index {idx}")

        nvs = views[0].get("nvs_sample", False) and not getattr(self, "_disable_nvs_sampling", False)
        align = views[0].get("cam_align", True)
        scale = views[0].get("scale_norm", False)
        prefix = self._draw_scale_norm_num_frames()
        if nvs and prefix > 1:
            raise NotImplementedError("A scale normalization prefix requires disabled NVS sampling")
        prefix = min(prefix, len(views)) if prefix > 1 else 0
        temporal = bool(scale and prefix and all(v.get("is_video", False) for v in views[:prefix]))

        for view in views:
            view["img"] = ToTensor(view["img"])
            depth = view["depthmap"]
            if not np.isfinite(depth).all() or not np.isfinite(view["camera_poses"]).all():
                raise ValueError(f"Non-finite depth or camera pose at index {idx}")
            view["valid_mask"] = depth > 0
            sky = depth == -1
            if sky.mean() > 0.995:
                sky.fill(False)
            view["sky_mask"] = sky
            view["nvs_sample"] = bool(nvs)
            view["is_target"] = False

            # Enhanced normals can be dense even when sensor depth is sparse.
            # Their validity does not depend on which depth source was chosen.
            normals = view.get("normals")
            if normals is not None and not np.isfinite(normals).all():
                raise ValueError(f"Non-finite normals at index {idx}")
            if normal_enabled and not closed and normals is not None:
                view["valid_mask_from_enhanced_normal"] = np.linalg.norm(normals, axis=-1) > 0
            else:
                view["valid_mask_from_enhanced_normal"] = np.zeros_like(depth, dtype=bool)
            if normals is None:
                view.pop("normals", None)

        if nvs:
            context, targets = self.viewsampler.sample_views(views, source_views)
            views = context + targets

        # Compute the inverse once, then unproject only after the final order
        # and origin are known. This also keeps points and poses in one frame.
        if align:
            world_to_first = np.linalg.inv(views[0]["camera_poses"])
        for view in views:
            if align:
                view["camera_poses"] = world_to_first @ view["camera_poses"]
            if "sparse_pts_cam" in view:
                pose = view["camera_poses"]
                view["pts3d"] = view["sparse_pts_cam"] @ pose[:3, :3].T + pose[:3, 3]
            else:
                points, valid = depthmap_to_absolute_camera_coordinates(**view)
                view["pts3d"] = points
                view["valid_mask"] = valid & np.isfinite(points).all(axis=-1)

        images = torch.stack([view["img"] for view in views])
        if self.seed:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed((int(self.seed) + int(idx)) % (2**63 - 1))
                images = self.transform(images)
        else:
            images = self.transform(images)
        if scale:
            self.apply_pointcloud_normalization(views, norm_mode="avg_dis", num_frames=prefix)
        for i, view in enumerate(views):
            view["img"] = images[i]
            view.setdefault("norm_factor", np.float32(1.0))
            view.setdefault("bad_case", False)
            view.setdefault("sample_mode", "unspecified")
            view["scale_norm_num_frames"] = np.int32(prefix)
            view["scale_norm_prefix_temporal"] = temporal
            view["rng"] = int.from_bytes(rng.bytes(4), "big")
            view["depth_enhancement_rand_closed"] = bool(closed)
            view["depth_enhancement_enabled"] = bool(depth_enabled)
            view["normal_enhancement_enabled"] = bool(normal_enabled)
            view["depth_enhancement_prob"] = prob
        return views

    def _apply_crop_and_resize(
        self, image, depthmap, intrinsics, resolution, rng=None, info=None, depth2normal=True,
        normalmap=None, extra_mask=None, *, sparse_depth=False,
    ):
        """Process image through center-crop and resize pipeline with optional augmentation.

        This method performs multi-stage image processing: converts to PIL format, crops around
        principal point, applies optional random augmentation, rescales with high-quality
        interpolation, and performs final precision cropping.

        Parameters:
            image: Input image as PIL Image or numpy array
            depthmap: Corresponding depth map aligned with image
            intrinsics: 3x3 camera intrinsic matrix
            resolution: Target output resolution tuple
            rng: Random generator for augmentation randomness
            info: Debug information string for error messages
            depth2normal: Whether to compute normal map
            normalmap: Normal map
            sparse_depth: Forward project measured points instead of sampling a dense map.
            extra_mask: Optional (H, W) boolean/uint8 numpy array that must
                travel through the exact same crop + resize pipeline as the
                depthmap (uses NEAREST-neighbour interpolation to preserve
                the categorical labelling). Passed in from callers that need
                a per-pixel semantic mask aligned with the final image (e.g.
                ``sky_mask`` for the depth-mask head).

        Returns:
            Tuple of (processed_image, processed_depthmap, adjusted_intrinsics, normalmap).
            The normal map is None if neither supplied nor requested.
            If ``extra_mask`` was provided, the mask (post-crop/resize) is
            appended as the last tuple element.
        """
        if not isinstance(image, PIL.Image.Image):
            image = PIL.Image.fromarray(image)

        if normalmap is None and depth2normal and getattr(self, "depth2normal", None) is not None:
            normalmap = self.depth2normal.from_frame(depthmap, intrinsics)

        # ``extra_mask`` (e.g. sky mask) is tracked alongside depthmap: we
        # emulate the exact same crop bboxes and rescale target so it stays
        # pixel-aligned after all three stages. bool -> uint8 -> bool round-trip
        # is required because cv2.resize does not accept bool dtype.
        _has_extra_mask = extra_mask is not None
        if _has_extra_mask:
            _extra_dtype_bool = extra_mask.dtype == np.bool_
            extra_mask = np.ascontiguousarray(extra_mask.astype(np.uint8))

        W, H = image.size
        cx, cy = intrinsics[:2, 2].round().astype(int)
        min_margin_x = min(cx, W - cx)
        min_margin_y = min(cy, H - cy)
        assert min_margin_x > W / 5, f"Bad principal point in view={info}"
        assert min_margin_y > H / 5, f"Bad principal point in view={info}"
        l, t = cx - min_margin_x, cy - min_margin_y
        r, b = cx + min_margin_x, cy + min_margin_y
        crop_bbox = (l, t, r, b)

        if normalmap is not None:
            image, depthmap, intrinsics, normalmap = cropping.crop_image_depthmap(
                image, depthmap, intrinsics, crop_bbox, normalmap=normalmap
            )
        else:
            image, depthmap, intrinsics = cropping.crop_image_depthmap(
                image, depthmap, intrinsics, crop_bbox
            )
        if _has_extra_mask:
            extra_mask = extra_mask[t:b, l:r]

        W, H = image.size
        target_resolution = np.array(resolution)
        if self.aug_crop > 1:
            target_resolution += (
                rng.integers(0, self.aug_crop)
                if not self._seq_aug_crop_enabled
                else self.delta_target_resolution
            )
        elif 0 < self.aug_crop < 1:
            delta_target_ratio = rng.random() * (1. / self.aug_crop - 1.)
            delta_target_resolution = (np.array(resolution) * delta_target_ratio).astype("int")
            target_resolution += (
                delta_target_resolution
                if not self._seq_aug_crop_enabled
                else self.delta_target_resolution
            )

        if normalmap is not None:
            image, depthmap, intrinsics, normalmap = cropping.rescale_image_depthmap(
                image, depthmap, intrinsics, target_resolution, normalmap=normalmap, sparse_depth=sparse_depth
            )
        else:
            image, depthmap, intrinsics = cropping.rescale_image_depthmap(
                image, depthmap, intrinsics, target_resolution, sparse_depth=sparse_depth
            )
        if _has_extra_mask:
            # Match ``rescale_image_depthmap``: cv2.resize is called with the
            # PIL ``image.size`` (W, H) target — the same one it just used for
            # depthmap — so mask stays byte-perfect aligned.
            extra_mask = cv2.resize(
                extra_mask, image.size, interpolation=cv2.INTER_NEAREST,
            )

        intrinsics2 = cropping.camera_matrix_of_crop(
            intrinsics, image.size, resolution, offset_factor=0.5
        )
        crop_bbox = cropping.bbox_from_intrinsics_in_out(
            intrinsics, intrinsics2, resolution
        )

        if normalmap is not None:
            image, depthmap, intrinsics2, normalmap = cropping.crop_image_depthmap(
                image, depthmap, intrinsics, crop_bbox, normalmap=normalmap
            )
        else:
            image, depthmap, intrinsics2 = cropping.crop_image_depthmap(
                image, depthmap, intrinsics, crop_bbox
            )
        if _has_extra_mask:
            _l, _t, _r, _b = crop_bbox
            extra_mask = extra_mask[_t:_b, _l:_r]
            if _extra_dtype_bool:
                extra_mask = extra_mask.astype(bool)

        if _has_extra_mask:
            return image, depthmap, intrinsics2, normalmap, extra_mask
        return image, depthmap, intrinsics2, normalmap
