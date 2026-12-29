"""H5-backed PanoCARLA (synthetic CARLA panorama) multi-view loader.

Reads per-clip H5 files written by
the native H5 packer.

PanoCARLA (PVDepth, ICML2026) is a synthetic panoramic video dataset rendered
in CARLA 0.9.16: 126k equirectangular panoramas (2400x1200) with metric GT
depth, CARLA semantic segmentation, and vehicle poses, along continuous driving
routes across 8 towns. The packer splits each ERP panorama into perspective
faces (cube_600: 6 faces / face21_600: 21 faces), converts the metric RADIAL
depth to z-along-optical-axis, and -- crucially -- keeps a SKY SENTINEL: pixels
tagged sky by the pixel-accurate CARLA segmentation (id 11) are stored as
``depth == -1``, while every other invalid pixel is ``0``. This is the opposite
choice from Holo360D (which merged its unreliable NaN-sky into invalid); here
the seg-sky is exact GT, so the -1 sentinel is trustworthy and lets the
downstream sky loss/handling distinguish "sky" from "no data".

The face-major H5 groups use uint8 normals and c2w poses in a single
per-clip world. ``PanoBase_H5_Multi`` provides the sampling controls:

* ``sample_probs`` selects/combines ``random``, ``temporal`` and ``spatial``;
* ``polar_face_prob`` down-weights cube ``up``/``down`` whenever only a subset
  of faces is sampled (full six-face surrounds intentionally keep both);
* ``min_frames``/``max_frames``, ``random_frame_sampling`` and
  ``frame_sample_window`` control the spatial mode's temporal coverage;
* ``video_prob`` controls whether temporal samples remain ordered.

PanoCARLA's packer writes cube face names ``+X,-X,+Y,-Y,up,down``, so the
parent's automatic polar suppression applies without any dataset-specific
heuristic. ``face21_600`` has no named polar faces and therefore remains
unweighted.

Conventions baked into the H5 at pack time:
  * ERP = Z-up: theta=(1-u)*2pi, phi=v*pi (v=0 zenith, v=1 nadir; no mirror).
  * depth = metric metres, z-along-optical-axis (radial * cos_theta at pack).
  * pose -> pano c2w: C=(x, -y, z), R=Rz(-deg2rad(yaw)+pi) -- CARLA left-handed
    (X-fwd, Y-right, Z-up, yaw deg) mapped to OpenCV right-handed via Y-flip.
Depth is real metric GT, so ``is_metric=True``.

Parent's ``_read_depth_from_h5`` keeps the -1 sky (it only maps nan/+inf to 0),
so no override is needed: "valid = depth > 0" still excludes both sky and
invalid, while ``depthmap == -1`` recovers the sky mask downstream.
"""
from __future__ import annotations

from worldmirror3.datasets.loaders._base.pano_base_h5 import PanoBase_H5_Multi


class PanoCARLA_H5_Multi(PanoBase_H5_Multi):
    """PanoCARLA loader for ``cube_600`` and ``face21_600`` packs."""

    DATASET_NAME = "panocarla"
    _FACE_SIZE = 600
    _CACHE_PREFIX = "panocarla"
    _LOG_TAG = "PanoCARLA_H5"

    def __init__(
        self,
        *args,
        split: str = "train",
        ROOT: str,
        group: str = "cube_600",
        min_frames_per_scene: int = 1,
        max_open_files: int = 8,
        min_frames: int | None = None,
        max_frames: int | None = None,
        random_frame_sampling: bool = True,
        frame_sample_window: int | None = 15,
        sample_probs: dict | None = None,
        polar_face_prob: float = 0.05,
        video_prob=None,
        spatial_ordered_prob: float = 0.9,
        block_shuffle=None,
        fix_interval_prob=None,
        max_interval: int | None = None,
        **kwargs,
    ):
        """Build a PanoCARLA loader with the shared panorama sampling interface.

        ``sample_probs`` accepts any positive-weight combination of
        ``{"random", "temporal", "spatial"}``; values are normalized by the
        parent loader. For ``cube_600``, ``polar_face_prob`` is the relative
        probability of choosing ``up``/``down`` versus a side face whenever a
        mode samples only a face subset. Set it to ``None`` or ``>=1`` to
        disable suppression. Full-surround spatial samples keep all six faces.
        """
        super().__init__(
            *args,
            split=split,
            ROOT=ROOT,
            group=group,
            min_frames_per_scene=min_frames_per_scene,
            max_open_files=max_open_files,
            min_frames=min_frames,
            max_frames=max_frames,
            random_frame_sampling=random_frame_sampling,
            frame_sample_window=frame_sample_window,
            sample_probs=sample_probs,
            polar_face_prob=polar_face_prob,
            video_prob=video_prob,
            spatial_ordered_prob=spatial_ordered_prob,
            block_shuffle=block_shuffle,
            fix_interval_prob=fix_interval_prob,
            max_interval=max_interval,
            **kwargs,
        )
