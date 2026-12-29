"""Reproduce the RGB registration used for Delta3R's 7-Scenes reference."""

from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

# Approximate Kinect calibration used by SimpleRecon's 7scenes_preprocessing.py.
# https://github.com/nianticlabs/simplerecon/blob/main/data_scripts/7scenes_preprocessing.py
DEPTH_TO_RGB = np.array([
    [0.99996518012567637, 0.0026765126468950343, -0.0079041012313000904, -0.025558943178152542],
    [-0.0027409311281316700, 0.99996302803027592, -0.0081504520778013286, 0.00010109636268061706],
    [0.0078819942130445332, 0.0081718328771890631, 0.99993554558014031, 0.0020318321729487039],
])
RGB_K = np.array([[525, 0, 320], [0, 525, 240], [0, 0, 1]], dtype=np.float32)
DEPTH_K = np.array([[585, 0, 320], [0, 585, 240], [0, 0, 1]], dtype=np.float32)
MASKS = Path(__file__).with_name("sevenscenes_invalid.npz")


def project_depth(mm):
    """Project uint16 millimeters to the RGB grid with a nearest-surface z-buffer."""
    if mm.shape != (480, 640) or mm.dtype != np.uint16:
        raise ValueError("Expected 640×480 uint16 depth in millimeters")
    y, x = np.nonzero(mm)
    z = mm[y, x].astype(np.float32) / 1000
    xyz = np.stack(((x + 0.5 - 320) / 585 * z, (y + 0.5 - 240) / 585 * z, z))
    rgb = DEPTH_TO_RGB[:, :3] @ xyz + DEPTH_TO_RGB[:, 3:]
    u, v = np.rint(rgb[:2] / rgb[2] * 525 + RGB_K[:2, 2:]).astype(np.int32)
    inside = (u >= 0) & (u < 640) & (v >= 0) & (v < 480)
    depth = np.full(mm.shape, np.inf, dtype=np.float32)
    np.minimum.at(depth, (v[inside], u[inside]), rgb[2, inside])
    depth[np.isinf(depth)] = 0
    # Match historical float32 quantization, including uint16 wrap for sentinels.
    return (depth * 1000).astype(np.uint16)


def load_registration(meta, intrinsic, count):
    """Return per-frame flags only for the original packed sensor grid."""
    if meta.get("depth_registration") == "projected_to_rgb" and np.array_equal(intrinsic, RGB_K):
        return None
    if not np.array_equal(intrinsic, DEPTH_K) or meta.get("depth_format") != "uint16_png_div1000":
        raise ValueError("Unknown 7-Scenes calibration or depth encoding. See docs/en/evaluation-data.md.")
    key = meta["scene_path"]
    with np.load(MASKS, allow_pickle=False) as archive:
        if key not in archive or len(archive[key + "_sha256"]) != count:
            raise ValueError(f"Unsupported 7-Scenes sequence or frame count: {key}")
        return archive[key], archive[key + "_sha256"]


def read_registered_depth(path, registration, index):
    flags, hashes = registration
    mm = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mm is None or sha256(mm).hexdigest() != hashes[index]:
        raise ValueError(f"Unexpected packed 7-Scenes depth or frame order: {path}")
    # SpatialBench merged raw 65535 and 0. Only the former was projected by
    # the reference preprocessing, so these bits matter even after clipping.
    invalid = np.unpackbits(flags[index]).reshape(mm.shape).view(bool)
    mm[invalid] = 65535
    return project_depth(mm).astype(np.float32) / 1000
