"""H5-backed Rawmantic / LivingSpace loader.

One H5 contains two synchronized cameras:

* cam0 / ``left``: temporally coherent reference trajectory.
* cam1 / ``third``: random wide-baseline view for spatial supervision.

Temporal sampling is therefore intentionally Left-only. Spatial sampling takes
Left+Third at matching source frame IDs. The default 0.75/0.15/0.10
temporal/spatial/random mixture keeps temporal supervision dominant, retains
synchronized wide-baseline pairs, and adds a small amount of unordered
cross-camera diversity without pretending Third is a continuous video camera.
"""
from __future__ import annotations

import os.path as osp

import hdf5plugin  # noqa: F401  (must precede H5 reads)
import numpy as np

from worldmirror3.datasets.loaders.kitscenes_h5 import KITScenes_H5_Multi
from worldmirror3.datasets.common.h5.views import copy_view
from wm_common.data.storage.frames import CorruptRGB, FrameReader


class Rawmantic_H5_Multi(KITScenes_H5_Multi):
    """Rawmantic Left+Third per-trajectory H5 loader."""

    CACHE_VERSION = 2
    DATASET_NAME = "Rawmantic"
    NORMAL_SOURCE = "dataset_gt"
    _CACHE_TAG = "rawmantic_h5"
    _SPLIT_POOLS = {}
    _EDGE_RTOL = 0.0
    _FAR_CLAMP_M = 0.0

    _DEFAULT_SAMPLE_PROBS = {
        "temporal": 0.75,
        "spatial": 0.15,
        "random": 0.10,
    }
    # Keep 10% unordered augmentation inside the temporal mode. Together with
    # the 0.75 temporal-mode weight, the default strictly ordered share is
    # 0.75 * 0.90 = 0.675 of all samples.
    _DEFAULT_VIDEO_PROB = 0.9
    LEFT_CAMERA_INDEX = 0

    def _accept_h5_path(self, h5_path):
        """Ignore explicitly quarantined/stale backup packs."""
        basename = osp.basename(h5_path).lower()
        return ".stale_" not in basename and ".backup_" not in basename

    def __init__(
        self,
        ROOT,
        *args,
        video=True,
        max_interval=16,
        nvs_sample=True,
        cameras=None,
        min_frames=None,
        sample_probs=None,
        scan_workers=32,
        video_prob=None,
        block_shuffle=None,
        fix_interval_prob=1.0,
        **kwargs,
    ):
        super().__init__(
            ROOT,
            *args,
            video=video,
            max_interval=max_interval,
            nvs_sample=nvs_sample,
            cameras=cameras,
            min_frames=min_frames,
            sample_probs=sample_probs,
            scan_workers=scan_workers,
            video_prob=video_prob,
            block_shuffle=block_shuffle,
            fix_interval_prob=fix_interval_prob,
            **kwargs,
        )

    def _sample_temporal(self, scene_id, num_views, rng):
        """Sample only the coherent Left camera through time."""
        cams = self.scene_cams[scene_id]
        ci = self.LEFT_CAMERA_INDEX if self.LEFT_CAMERA_INDEX in cams else int(cams[0])
        n = int(self.scene_cam_nrows[scene_id][ci])
        if getattr(self, "_strict_no_repeat", False) and n < num_views:
            return self._sample_all_unique(scene_id, num_views, rng)
        rows = list(range(n))
        ref = int(rng.integers(max(1, n - num_views + 1)))
        pos, ordered_video = self.extract_view_sequence(
            num_views,
            ref,
            rows,
            rng,
            max_interval=self.max_interval,
            video_prob=self.video_prob,
            fix_interval_prob=self.fix_interval_prob,
            block_shuffle=self.resolve_block_shuffle(self.block_shuffle),
        )
        return [(ci, int(rows[p])) for p in pos], ordered_video

    def _fetch_views(self, idx, resolution, rng, num_views):
        start_id = int(self.start_img_ids[idx])
        scene_id = int(self.sceneids[start_id])
        h5path = self.scene_h5[scene_id]
        h5 = self._get_h5(h5path)
        label = self.scenes[scene_id]

        modes = list(self.sample_probs)
        probabilities = np.asarray(
            [self.sample_probs[name] for name in modes], dtype=np.float64
        )
        if probabilities.sum() <= 0:
            modes = ["temporal"]
            probabilities = np.ones(1, dtype=np.float64)
        probabilities /= probabilities.sum()
        mode = modes[int(rng.choice(len(modes), p=probabilities))]
        if mode == "temporal":
            pairs, ordered_video = self._sample_temporal(
                scene_id, num_views, rng
            )
        elif mode == "spatial":
            pairs, ordered_video = self._sample_spatial(
                scene_id, num_views, rng
            )
        else:
            pairs, ordered_video = self._sample_random(
                scene_id, num_views, rng
            )
        if (
            getattr(self, "_strict_no_repeat", False)
            and len(set(pairs)) < num_views
        ):
            pairs, ordered_video = self._sample_all_unique(
                scene_id, num_views, rng
            )

        readers = {}
        views = []
        for camera_index, row in pairs:
            group = h5[f"cam{camera_index}"]
            if camera_index not in readers:
                readers[camera_index] = FrameReader(group)
            try:
                image, depth, normal = readers[camera_index].read(row)
            except CorruptRGB:
                continue
            np.nan_to_num(depth, copy=False, posinf=0, neginf=0)
            intrinsics = group["intrinsics"][row].astype(np.float32).copy()
            camera_pose = group["poses"][row].astype(np.float32).copy()
            source_frame = int(group["frame_idx"][row])
            camera_name = str(
                group.attrs.get("camera_name", f"cam{camera_index}")
            )
            try:
                image, depth, intrinsics, normal = self._apply_crop_and_resize(
                    image,
                    depth,
                    intrinsics,
                    resolution,
                    rng=rng,
                    info=(label, camera_name, source_frame),
                    normalmap=normal,
                )
            except Exception:
                continue
            views.append(
                dict(
                    img=image,
                    depthmap=depth.astype(np.float32),
                    normals=normal,
                    camera_poses=camera_pose,
                    camera_intrs=intrinsics,
                    dataset=self.DATASET_NAME,
                    label=label,
                    instance=(
                        f"{h5path}::{camera_name}::"
                        f"row={row}::frame={source_frame}"
                    ),
                    sample_mode=mode,
                    is_metric=self.is_metric,
                    is_video=ordered_video,
                    nvs_sample=self.nvs_sample,
                    scale_norm=True,
                    cam_align=True,
                )
            )

        while 0 < len(views) < num_views:
            views.append(copy_view(views[-1]))
        return views
