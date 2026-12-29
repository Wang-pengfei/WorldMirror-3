"""Geometry-consistent virtual pinhole-camera rotation, before resize/crop.

Q maps new-camera rays to old-camera rays. Therefore C2W'=C2W@Q,
pixel_old ~ K@Q@inv(K')@pixel_new, Z'=Z_old/(Q@ray_new).z,
and n'=Q.T@n. No translation, hallucinated borders, or GT-only rotations.
"""

import cv2
import numpy as np


def rotation_xyz_degrees(angles):
    x, y, z = np.radians(np.asarray(angles, dtype=np.float64))
    cx, cy, cz = np.cos([x, y, z])
    sx, sy, sz = np.sin([x, y, z])
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def build_rotation_map(intrinsics, shape, rotation, max_zoom=2.0, *, corners_only=False):
    """Fit a fully supported centered virtual camera; reject insufficient FOV.

    A positive-depth projective map takes the rectangular output to a convex
    quadrilateral, so checking its four corners bounds every output ray.
    """
    h, w = shape
    k = np.asarray(intrinsics, dtype=np.float64)
    q = np.asarray(rotation, dtype=np.float64)
    corners = np.array([[0, 0, 1], [w - 1, 0, 1], [0, h - 1, 1], [w - 1, h - 1, 1]], dtype=float).T

    def fit(zoom):
        ko = k.copy()
        ko[0, 0] *= zoom
        ko[1, 1] *= zoom
        ko[0, 2] = (w - 1) / 2
        ko[1, 2] = (h - 1) / 2
        rays = q @ np.linalg.inv(ko) @ corners
        pixels = k @ rays
        uv = pixels[:2] / pixels[2:]
        valid = (
            (rays[2] > 1e-6).all()
            and (uv[0] >= 1).all()
            and (uv[0] <= w - 2).all()
            and (uv[1] >= 1).all()
            and (uv[1] <= h - 2).all()
        )
        return bool(valid), ko

    if not fit(max_zoom)[0]:
        raise ValueError("Requested camera rotation exceeds available image support")
    lo, hi = 1.0, float(max_zoom)
    if fit(lo)[0]:
        hi = lo
    else:
        for _ in range(24):
            mid = (lo + hi) / 2
            if fit(mid)[0]:
                hi = mid
            else:
                lo = mid
    _, ko = fit(hi)
    if corners_only:
        return ko.astype(np.float32), hi
    yy, xx = np.mgrid[:h, :w]
    pixels = np.stack([xx, yy, np.ones_like(xx)], axis=-1).astype(np.float64)
    rays = pixels @ np.linalg.inv(ko).T @ q.T
    old = rays @ k.T
    uv = old[..., :2] / old[..., 2:]
    return uv.astype(np.float32), rays[..., 2].astype(np.float32), ko.astype(np.float32), hi


def rotate_camera_view(
    image, depth, intrinsics, pose, normals, rotation, max_zoom=2.0, *, prepared_map=None
):
    """Return warped RGB, Z-depth, K, C2W, normals, and actual focal zoom.

    RGB uses bilinear interpolation. Geometry uses nearest-neighbor samples
    to avoid inventing depth across holes/discontinuities; the sampled old Z
    is converted to the new camera Z along the exact destination ray.
    """
    q = np.asarray(rotation, dtype=np.float64)
    if np.array_equal(q, np.eye(3)):
        return image, depth, intrinsics, pose, normals, 1.0
    uv, zfactor, ko, zoom = (
        prepared_map
        if prepared_map is not None
        else build_rotation_map(intrinsics, image.shape[:2], q, max_zoom)
    )
    mapx, mapy = uv[..., 0], uv[..., 1]
    rgb = cv2.remap(np.asarray(image), mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    new_depth = None
    if depth is not None:
        old_depth = cv2.remap(
            np.asarray(depth, dtype=np.float32),
            mapx,
            mapy,
            cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
        )
        new_depth = np.where(
            (old_depth > 0) & np.isfinite(old_depth) & (zfactor > 1e-6),
            old_depth / np.maximum(zfactor, 1e-6),
            0,
        ).astype(np.float32)
    new_normals = None
    if normals is not None:
        old_normals = cv2.remap(
            np.asarray(normals, dtype=np.float32),
            mapx,
            mapy,
            cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
        )
        new_normals = old_normals @ q.astype(np.float32)
        length = np.linalg.norm(new_normals, axis=-1, keepdims=True)
        new_normals = np.where(
            np.isfinite(length) & (length > 1e-6), new_normals / np.maximum(length, 1e-6), 0
        ).astype(np.float32)
    qo = np.eye(4)
    qo[:3, :3] = q
    new_pose = (np.asarray(pose, dtype=np.float64) @ qo).astype(np.float32)
    return rgb, new_depth, ko, new_pose, new_normals, float(zoom)
