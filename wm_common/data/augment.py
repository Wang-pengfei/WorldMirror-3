"""Online sequence transforms, applied after selection and native RGB-D decoding."""

import cv2
import numpy as np
from PIL import Image
from .image import ImageAugmentation
from .projection import resize_sparse_depth

from .camera_rotation import build_rotation_map, rotation_xyz_degrees


def color_transform():
    return ImageAugmentation(apply_aug=True)


def crop_offsets(size, seed, count):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    jitter = 1 / 0.77 - 1
    shared = rng.random() * jitter if rng.random() < 0.5 else None
    for _ in range(count):
        ratio = rng.random() * jitter
        yield (size * (ratio if shared is None else shared)).astype(int)


def crop(rgb, depth, k, normal, size, delta, *, sparse_depth=False):
    h, w = rgb.shape[:2]
    k = k.copy()  # Rotation maps share the same intrinsics across frames.
    cx, cy = k[:2, 2].round().astype(int)
    dx, dy = min(cx, w - cx), min(cy, h - cy)
    if dx <= w / 5 or dy <= h / 5:
        raise ValueError("Invalid principal point for H5 crop")
    region = np.s_[cy - dy : cy + dy, cx - dx : cx + dx]
    k[:2, 2] -= (cx - dx, cy - dy)
    source = np.array([2 * dx, 2 * dy])
    scale = max((size + delta) / source) + 1e-8
    resized = np.floor(source * scale).astype(int)
    kernel = Image.Resampling.LANCZOS if scale < 1 else Image.Resampling.BICUBIC
    image = Image.fromarray(rgb[region]).resize(resized, kernel)
    if sparse_depth and depth is not None:
        depth = resize_sparse_depth(depth[region], resized, scale)
    elif depth is not None:
        depth = cv2.resize(depth[region], resized, interpolation=cv2.INTER_NEAREST)
    if normal is not None:
        normal = cv2.resize(normal[region], resized, interpolation=cv2.INTER_LINEAR)
        normal /= np.linalg.norm(normal, axis=-1, keepdims=True) + 1e-8
    # Resize in pixel-corner coordinates, then restore OpenCV pixel centers.
    k[:2, 2] += 0.5
    k[:2] *= scale
    k[:2, 2] -= (source * scale - resized) / 2
    k[:2, 2] -= 0.5
    target = k.copy()
    target[:2, 2] += 0.5
    target[:2, 2] -= (resized - size) / 2
    target[:2, 2] -= 0.5
    x, y = np.round(k[:2, 2] - target[:2, 2]).astype(int)
    w, h = size
    region = np.s_[y : y + h, x : x + w]
    k[:2, 2] -= (x, y)
    return (np.asarray(image.crop((x, y, x + w, y + h))),
            None if depth is None else depth[region], k,
            None if normal is None else normal[region])


def kitti_rotation(file, seed):
    rng = np.random.default_rng(seed)
    for _ in range(32):
        rotation = rotation_xyz_degrees([rng.uniform(4, 6.3), rng.uniform(0, 0), rng.uniform(0, 0)])
        try:
            for name in file:
                if name.startswith("cam"):
                    cam = file[name]
                    shape = (int(cam.attrs["height"]), int(cam.attrs["width"]))
                    build_rotation_map(cam["intrinsics"][0], shape, rotation, corners_only=True)
            return rotation
        except ValueError:
            continue
    return None
