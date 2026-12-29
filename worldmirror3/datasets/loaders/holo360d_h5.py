"""H5-backed Holo360D (real-world panorama) multi-view loader.

Reads per-scene H5 files written by
the native H5 packer.

Holo360D (ECCV 2026) is the first large-scale REAL-WORLD 360° panorama 3D
dataset: 109k equirectangular panoramas with LiDAR-derived GT depth, captured
along continuous indoor/outdoor trajectories. The packer splits each ERP
panorama into perspective faces (cube_720: 6 faces / face21_720: 21 faces),
converts the radial GT depth to z-along-optical-axis, and -- crucially --
applies the OFFICIAL per-frame validity mask BEFORE the split so the capture
rig / photographer / nearby people & hands are already zeroed out (depth=0,
i.e. invalid). No online masking is needed here.

The H5 uses face-major groups with uint8 normals and c2w poses in a single
per-scene world. ``PanoBase_H5_Multi`` handles temporal, spatial and random
sampling, including ``video_prob``-driven ordering.

Pose convention (baked into the H5 at pack time, no action needed here): the
stored ``poses`` are ``c2w = [[R.T, C], [0,1]]`` where the pose.txt R is
world->cam and C is the camera centre -- validated by cross-frame fusion
(chamfer-median 3-5 cm). Depth is real metric GT, so ``is_metric=True``.
"""
from __future__ import annotations

from worldmirror3.datasets.loaders._base.pano_base_h5 import PanoBase_H5_Multi


class Holo360D_H5_Multi(PanoBase_H5_Multi):
    """Holo360D loader for ``cube_720`` and ``face21_720`` packs."""

    DATASET_NAME = "holo360d"
    _CACHE_PREFIX = "holo360d"
    _LOG_TAG = "Holo360D_H5"

    def __init__(self, *args, group: str = "cube_720", **kwargs):
        super().__init__(*args, group=group, **kwargs)
