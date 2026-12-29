"""Calibrated Oxford Spires reader for the processed LingBot-Map benchmark layout."""

import os
from typing import Dict, List, Optional
import numpy as np
from PIL import Image
from wm_common.evaluation.data.multiview_dataset import MultiViewDataset

_BENCH_EXCLUDED_SCENES = [
    "blenheim-palace-01",
    "blenheim-palace-02",
    "blenheim-palace-05",
    "christ-church-01",
]


class OxfordSpiresBench(MultiViewDataset):
    """Oxford Spires reading the lingbot-map benchmark-processed layout:

        ROOT/{scene}/
            images/{frame:06d}.png      # rectified pinhole frames
            poses_c2w.txt               # N lines, 16 floats = 4x4 C2W row-major
            intrinsics.txt              # "fx fy cx cy width height"

    Frames are taken in order with stride ``kf_every`` (benchmark uses 12);
    images are width-anchored aspect-preserve resized (no crop) to target_width.
    Keeps metric camera-to-world poses for the independent benchmark bridge.
    """

    def __init__(
        self,
        *args,
        ROOT: str,
        target_width: int,
        patch_size: int = 14,
        kf_every: int = 12,
        max_frames: int = -1,
        seq_names: Optional[List[str]] = None,
        **kwargs,
    ):
        self.ROOT = ROOT
        self.target_width = target_width
        self.kf_every = kf_every
        self.max_frames = max_frames
        self.dataset_name = "oxford_spires_Pose"
        super().__init__(*args, patch_size=patch_size, **kwargs)
        cand = (
            seq_names
            if seq_names is not None
            else sorted(
                (
                    d
                    for d in os.listdir(ROOT)
                    if os.path.isdir(os.path.join(ROOT, d))
                    and d not in _BENCH_EXCLUDED_SCENES
                )
            )
        )
        self.ls_all_seqs = [
            s
            for s in cand
            if os.path.isfile(os.path.join(ROOT, s, "poses_c2w.txt"))
            and os.path.isdir(os.path.join(ROOT, s, "images"))
        ]
        if not self.ls_all_seqs:
            raise RuntimeError(
                f"OxfordSpiresBench: no benchmark-format scenes under {ROOT}"
            )
        print(
            f"OxfordSpiresBench: {len(self.ls_all_seqs)} scenes (kf_every={kf_every}): {self.ls_all_seqs}"
        )

    def __len__(self) -> int:
        return len(self.ls_all_seqs)

    def _load_poses(self, seq_dir: str) -> np.ndarray:
        arr = np.loadtxt(os.path.join(seq_dir, "poses_c2w.txt"), dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        return arr.reshape(-1, 4, 4)

    def _load_intrinsics(self, seq_dir: str):
        vals = np.loadtxt(
            os.path.join(seq_dir, "intrinsics.txt"), dtype=np.float64
        ).ravel()
        fx, fy, cx, cy = (vals[0], vals[1], vals[2], vals[3])
        return (fx, fy, cx, cy)

    def _fetch_views(self, idx: int, *args, **kwargs) -> List[Dict]:
        seq_name = self.ls_all_seqs[idx]
        seq_dir = os.path.join(self.ROOT, seq_name)
        poses = self._load_poses(seq_dir)
        fx, fy, cx, cy = self._load_intrinsics(seq_dir)
        n = len(poses)
        ids = list(range(0, n, self.kf_every))
        if self.max_frames > 0:
            ids = ids[: self.max_frames]
        views = []
        for k, i in enumerate(ids):
            img_path = os.path.join(seq_dir, "images", f"{i:06d}.png")
            if not os.path.isfile(img_path):
                continue
            img = Image.open(img_path).convert("RGB")
            W, H = img.size
            tw = int(self.target_width)
            th = max(
                int(H * (tw / W) // self.patch_size) * self.patch_size, self.patch_size
            )
            img = img.resize((tw, th), Image.Resampling.LANCZOS)
            sx, sy = (tw / W, th / H)
            K = np.array(
                [[fx * sx, 0, cx * sx], [0, fy * sy, cy * sy], [0, 0, 1]],
                dtype=np.float32,
            )
            views.append(
                {
                    "label": img_path,
                    "instance": f"{seq_name}_{i:06d}",
                    "img": img,
                    "camera_poses": poses[i].astype(np.float32),
                    "dataset": self.dataset_name,
                    "nvs_sample": False,
                    "scale_norm": False,
                    "cam_align": False,
                    "camera_intrs": K,
                }
            )
        if not views:
            raise RuntimeError(f"OxfordSpiresBench: no frames for {seq_name}")
        return views


class OxfordSpiresSpatialBenchDense(OxfordSpiresBench):
    """Oxford Spires adapter for ``sb_eval_package`` dense evaluations.

    This keeps the official LingBot-Map Oxford protocol intact:

    * benchmark-preprocessed, rectified ``images/{frame:06d}.png`` inputs;
    * sequence sampling with stride 12 by default;
    * width 518 with aspect-preserving, patch-14-aligned height;
    * the 10-scene benchmark subset after the four official exclusions;
    * camera-pose AUC plus trajectory ATE/RPE evaluation.

    Oxford Spires is appended to the SpatialBench *dense run* as an external
    trajectory benchmark. It is not part of SpatialBench's own scene index,
    so this adapter emits the same ``sb_*`` metadata contract consumed by
    :class:`SpatialBenchEvalMixin` directly.
    """

    def __init__(
        self,
        *args,
        density: str = "dense",
        dataset_name: str = "spatialbench_all_dsv",
        **kwargs,
    ):
        self.density = str(density)
        super().__init__(*args, **kwargs)
        self.dataset_name = str(dataset_name)
        self._sb_task_dataset_name = self.dataset_name

    def _fetch_views(self, idx: int, *args, **kwargs) -> List[Dict]:
        views = super()._fetch_views(idx, *args, **kwargs)
        for view in views:
            view["_sb_raw_c2w"] = np.asarray(
                view["camera_poses"], dtype=np.float32
            ).copy()
            width, height = view["img"].size
            view["depthmap"] = np.zeros((height, width), dtype=np.float32)
        return views

    def scene_keys(self):
        for name in self.ls_all_seqs:
            yield f"oxford_spires/{self.density}/{name}"

    def __getitem__(self, idx):
        from wm_common.evaluation.image import ToTensor

        raw_idx = idx[0] if isinstance(idx, (tuple, list, np.ndarray)) else idx
        views = self._fetch_views(int(raw_idx))
        seq_name = self.ls_all_seqs[int(raw_idx)]
        for position, view in enumerate(views):
            view["img"] = ToTensor(view["img"])
            raw_c2w = view.pop(
                "_sb_raw_c2w", np.asarray(view["camera_poses"], dtype=np.float32)
            )
            empty_mask = np.zeros_like(view["depthmap"], dtype=np.uint8)
            view.update(
                dataset=self.dataset_name,
                sb_gt_c2w=np.asarray(raw_c2w[:3, :], dtype=np.float32),
                sb_valid_mask=empty_mask,
                sb_sky_mask=empty_mask.copy(),
                sb_has_sky_mask=False,
                sb_scene_id=seq_name,
                sb_source_dataset="oxford_spires",
                sb_view_density=self.density,
                sb_tag_data_type="real",
                sb_tag_environment="outdoor",
                sb_tag_dynamics="static",
                sb_tag_view_type="normal",
                sb_frame_index=int(position * self.kf_every),
                sb_eval_metrics_csv="pose,trajectory",
                sb_depth_alignment="median",
                sb_supports_metric_depth=False,
                sb_gt_mesh_path="",
                sb_trajectory_protocol="lingbot_map",
            )
        return views
