"""Aria Synthetic Environments 704 px RGB and radial depth to upright pinhole."""

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation

# ASE 704 render calibration, also tabulated at
# https://scenezoo.readthedocs.io/en/stable/_modules/scenezoo/dataset/scene/ase.html
F = 297.6375381033778
K = np.array([[F, 0, 255.5], [0, F, 255.5], [0, 0, 1]])
RADIAL = [
    1,
    0.3650890375644368,
    -0.1738082418112771,
    -0.7534945484033189,
    2.434788882752295,
    -2.57786220300886,
    0.8788483538598834,
]


def projection():
    # Inverse clockwise rotation, then Aria fisheye projection (zero thin prism).
    row, col = np.indices((512, 512))
    x, y = (row - 255.5) / F, (255.5 - col) / F
    radius = np.hypot(x, y)
    theta = np.arctan(radius)
    scale = theta / radius * np.polynomial.polynomial.polyval(theta**2, RADIAL)
    x, y = x * scale, y * scale
    a, b = 0.0008005198595407136, -0.000294237814554143
    factor = 1 + 2 * (a * x + b * y)
    r2 = x * x + y * y
    u = F * (x * factor + a * r2) + 357.6599197217746
    v = F * (y * factor + b * r2) + 349.1922497127481
    return np.array([v, u]), np.sqrt(1 + radius**2)


def poses(path, limit):
    rows = np.loadtxt(path, delimiter=",", skiprows=1, usecols=range(3, 10), ndmin=2, max_rows=limit)
    device = np.tile(np.eye(4), (len(rows), 1, 1))
    device[:, :3, :3] = Rotation.from_quat(rows[:, 3:]).as_matrix()
    device[:, :3, 3] = rows[:, :3]
    camera = np.eye(4)
    camera[:3, 3] = [-0.007530096566173914, -0.01090854984158026, -0.003598063315542823]
    camera[:3, :3] = Rotation.from_quat(
        [0.32640934382849085, 0.029274992008313648, 0.033361059956531547, 0.9441858687689326]
    ).as_matrix() @ [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]
    return device @ camera


def rectify(rgb, depth, coords, ray):
    if rgb.shape != (704, 704, 3) or depth.shape != (704, 704):
        raise ValueError("Expected ASE 704x704 RGB and range")
    color = cv2.remap(rgb, coords[1].astype("f"), coords[0].astype("f"), cv2.INTER_LINEAR)
    z = map_coordinates(depth, coords, output=np.float64, order=1) / ray
    return color, np.floor(z).astype(np.float32)
