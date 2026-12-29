import numpy as np
import torch
import PIL.Image
from torch.utils.data import Dataset
import wm_common.utils.cropping as cropping
from wm_common.evaluation.image import ToTensor


class MultiViewDataset(Dataset):
    def __init__(self, *, resolution=None, patch_size=16, depth2normal=False, **kwargs):
        if depth2normal:
            raise ValueError("Normal supervision is not part of inference")
        self._configure_resolution(resolution)
        self.patch_size = patch_size
        self.depth2normal = None
        self.aug_crop = False
        self.seq_aug_crop = False
        self.depth_enhancement = False
        self.normal_enhancement = False
        self.num_views = None
        self.seed = 42
        self._skip_scenes = set()

    def __getitem__(self, idx):
        views = self._fetch_views(
            idx, self._resolution, np.random.default_rng(42 + idx), None
        )
        if not views:
            raise ValueError(f"Empty scene: {idx}")
        anchor = views[0].get("camera_poses", np.eye(4, dtype=np.float32))
        align = views[0].get("cam_align", True)
        for view in views:
            view["img"] = ToTensor(view["img"])
            if align and "camera_poses" in view:
                view["camera_poses"] = np.linalg.inv(anchor) @ view["camera_poses"]
        return views

    @staticmethod
    def _normalize_scene_name(name):
        """Trim mount-point + share-id from an absolute scene path so skip
        entries are portable across storage regions. Mirrors
        bp_universal.normalize_scene_name exactly (kept in sync intentionally;
        both sides normalise before comparing)."""
        name = str(name)
        if not name.startswith("/"):
            return name
        parts = name.strip("/").split("/")
        if len(parts) <= 2:
            return name
        return "/".join(parts[2:])

    @classmethod
    def _normalize_skip_scenes(cls, skip_scenes):
        if not skip_scenes:
            return frozenset()
        return frozenset((cls._normalize_scene_name(s) for s in skip_scenes))

    def _is_scene_skipped(self, scene_name):
        """True if scene_name matches any entry in the skip set.

        Matching tolerates the h5/non-h5 naming gap: the non-h5 loaders name a
        scene by its (region-trimmed) absolute path
        ``hunyuan/.../tartanair_processed/amusement/Easy/P001`` while the h5
        loader names the same scene by the short relative tail
        ``amusement/Easy/P001``. Both are normalised (mount+share trimmed) and
        then compared by path-segment SUFFIX: one is skipped if its segments are
        a tail of the other's (or they're equal). Segment-aligned so
        ``.../P001`` never matches ``.../XP001``.
        """
        if not self._skip_scenes:
            return False
        cand = self._normalize_scene_name(scene_name).strip("/").split("/")
        for sk in self._skip_scenes:
            skp = sk.strip("/").split("/")
            n = min(len(cand), len(skp))
            if n and cand[-n:] == skp[-n:]:
                return True
        return False

    def __len__(self):
        return len(self.scenes)

    def _configure_resolution(self, resolution):
        """Parse and validate resolution specification, storing as width-height tuple.

        Parameters:
            resolution: Either integer for square resolution or tuple of (width, height)
        """
        if resolution is None:
            self._resolution = None
            return
        if isinstance(resolution, int):
            width = height = resolution
        else:
            width, height = resolution
        assert isinstance(
            width, int
        ), f"Bad type for width={width!r} type(width)={type(width)!r}, should be int"
        assert isinstance(
            height, int
        ), f"Bad type for height={height!r} type(height)={type(height)!r}, should be int"
        self._resolution = (width, height)

    def _apply_crop_and_resize(
        self,
        image,
        depthmap,
        intrinsics,
        resolution,
        rng=None,
        info=None,
        depth2normal=True,
        normalmap=None,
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

        Returns:
            Tuple of (processed_image, processed_depthmap, adjusted_intrinsics) or (... , normalmap)
        """
        if not isinstance(image, PIL.Image.Image):
            image = PIL.Image.fromarray(image)
        if (
            normalmap is None
            and depth2normal
            and (getattr(self, "depth2normal", None) is not None)
        ):
            device = "cpu"
            depth_tensor = (
                torch.from_numpy(depthmap).float().to(device).unsqueeze(0).unsqueeze(0)
            )
            intrinsics_tensor = (
                torch.from_numpy(intrinsics).float().to(device).unsqueeze(0)
            )
            masks_tensor = (depth_tensor > 0).bool()
            with torch.no_grad():
                normals, _ = self.depth2normal(
                    depth_tensor, intrinsics_tensor, masks_tensor, scale=1.0
                )
                normalmap = normals.squeeze(0).permute(1, 2, 0).cpu().numpy()
        W, H = image.size
        cx, cy = intrinsics[:2, 2].round().astype(int)
        min_margin_x = min(cx, W - cx)
        min_margin_y = min(cy, H - cy)
        assert min_margin_x > W / 5, f"Bad principal point in view={info}"
        assert min_margin_y > H / 5, f"Bad principal point in view={info}"
        l, t = (cx - min_margin_x, cy - min_margin_y)
        r, b = (cx + min_margin_x, cy + min_margin_y)
        crop_bbox = (l, t, r, b)
        if normalmap is not None:
            image, depthmap, intrinsics, normalmap = cropping.crop_image_depthmap(
                image, depthmap, intrinsics, crop_bbox, normalmap=normalmap
            )
        else:
            image, depthmap, intrinsics = cropping.crop_image_depthmap(
                image, depthmap, intrinsics, crop_bbox
            )
        W, H = image.size
        target_resolution = np.array(resolution)
        if self.aug_crop > 1:
            target_resolution += (
                rng.integers(0, self.aug_crop)
                if not self.seq_aug_crop
                else self.delta_target_resolution
            )
        elif 0 < self.aug_crop < 1:
            delta_target_ratio = rng.random() * (1.0 / self.aug_crop - 1.0)
            delta_target_resolution = (
                np.array(resolution) * delta_target_ratio
            ).astype("int")
            target_resolution += (
                delta_target_resolution
                if not self.seq_aug_crop
                else self.delta_target_resolution
            )
        if normalmap is not None:
            image, depthmap, intrinsics, normalmap = cropping.rescale_image_depthmap(
                image, depthmap, intrinsics, target_resolution, normalmap=normalmap
            )
        else:
            image, depthmap, intrinsics = cropping.rescale_image_depthmap(
                image, depthmap, intrinsics, target_resolution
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
        if normalmap is not None:
            return (image, depthmap, intrinsics2, normalmap)
        return (image, depthmap, intrinsics2)
