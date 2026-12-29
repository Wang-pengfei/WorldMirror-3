"""KITTI-360 H5 loader (kitti360_h5).

KITTI-360 ships RAW sparse Velodyne LiDAR. The H5 were first packed sensor-only
(pack_kitti360_h5.py), then dense **infinidepth depth** (RAW, no edge clean) and
**MoGe normal** (uint8) were grafted in per camera group
(format_version 2). It reuses the KITScenes
per-camera-dense H5 loader wholesale: depth defaults to the dense infinidepth
(``depth_enhancement`` True), falling back to the sparse LiDAR (idx+z rebuilt to
Hc x Wc) when off or absent; normals come from the grafted MoGe map
(``normal_enhancement`` True). The parent loader gates both on ``if ... in g``,
so any group still lacking them degrades gracefully (sparse depth / depth2normal).

Two rectified perspective cameras (image_00 / image_01, uniform 1408x376), one
group per camera. Sampling modes (temporal / spatial / random) are inherited.

**Online depth cleaning**: the per-camera maskline crop (top ~42% zeroed — no
LiDAR coverage there) is BAKED into the H5 at pack time (format_version 3,
``maskline_baked=True``), applied to BOTH the dense infinidepth and the sparse
LiDAR. Only dense depth receives the online edge filter before resizing.
Both paths clip far distances and preserve the separate normal mask.
"""
from worldmirror3.datasets.loaders.kitscenes_h5 import KITScenes_H5_Multi


class KITTI360_H5_Multi(KITScenes_H5_Multi):
    """KITTI-360, per-camera-dense HDF5 (see module docstring). maskline crop is
    baked into the H5; the online edge filter (rtol=0.05) is inherited from the
    parent. MoGe normal untouched."""

    DATASET_NAME = "KITTI360"
    _CACHE_TAG = "kitti360_h5"

    # KITTI-360 velodyne reaches ~80m (the original packer used DEPTH_MAX=80);
    # clamp the infinidepth's far extrapolation to match. Edge filter inherited.
    _FAR_CLAMP_M = 80.0

    # No split-UUID txt files (packed to a flat dir). Any split -> scan ALL H5
    # under ROOT (parent's _allowed_uuids returns None for unknown splits).
    _SPLIT_POOLS = {}
