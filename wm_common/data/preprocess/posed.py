"""Sparse supervision for calibrated image sequences without released depth."""

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .driving import project
from .pack import image
from .sources import frame


def views(root, source):
    if source == "mapfree":

        def entries(name):
            with (root.parent / name).open() as f:
                for line in f:
                    if line.strip() and not line.startswith("#"):
                        path, *params = line.split()
                        if Path(path).parent.name == root.name:
                            yield Path(path).name, np.asarray(params, float)

        calibration = dict(entries("intrinsics.txt"))
        for name, row in sorted(entries("poses.txt")):
            fx, fy, cx, cy, w, h = calibration[name]
            pose = np.eye(4)
            pose[:3, :3] = Rotation.from_quat(row[[1, 2, 3, 0]]).as_matrix().T
            pose[:3, 3] = -pose[:3, :3] @ row[4:]
            yield root / name, (w, h), np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), None, pose
    else:
        meta = json.loads((root / "transforms.json").read_text())
        if meta["camera_model"] != "OPENCV":
            raise ValueError("Expected DL3DV OPENCV calibration")
        k = np.array([[meta["fl_x"], 0, meta["cx"]], [0, meta["fl_y"], meta["cy"]], [0, 0, 1]])
        dist = np.array([meta[key] for key in ("k1", "k2", "p1", "p2")])
        for row in sorted(meta["frames"], key=lambda r: r["file_path"]):
            path = Path(row["file_path"])
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Invalid DL3DV frame path")
            pose = np.asarray(row["transform_matrix"]) @ np.diag([1, -1, -1, 1])
            yield root / path, (meta["w"], meta["h"]), k, dist, pose


def triangulate(first, second):
    _, k, pose, gray = first
    _, k2, pose2, other = second
    uv = cv2.goodFeaturesToTrack(gray, 4000, 0.005, 5)
    if uv is None:
        return np.zeros(gray.shape, np.float32)
    xy, ok, _ = cv2.calcOpticalFlowPyrLK(gray, other, uv, None)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(other, gray, xy, None)
    keep = (ok & valid).ravel().astype(bool) & (np.linalg.norm((back - uv)[:, 0], axis=1) < 1)
    if not keep.any():
        return np.zeros(gray.shape, np.float32)
    a, b = uv[keep, 0], xy[keep, 0]
    relative = np.linalg.solve(pose2, pose)
    points = cv2.triangulatePoints(np.c_[k, np.zeros(3)], k2 @ relative[:3], a.T, b.T).T
    with np.errstate(divide="ignore", invalid="ignore"):
        xyz = points[:, :3] / points[:, 3:]
        right = xyz @ relative[:3, :3].T + relative[:3, 3]

        def error(p, cam, target):
            return np.linalg.norm((p @ cam[:2].T) / p[:, 2:] - target, axis=1)

        # Reject near-parallel rays and inconsistent or behind-camera matches.
        angle = np.linalg.norm(np.cross(xyz, right @ relative[:3, :3]), axis=1)
        angle /= np.linalg.norm(xyz, axis=1) * np.linalg.norm(right, axis=1)
        mask = (
            (xyz[:, 2] > 0)
            & (right[:, 2] > 0)
            & (angle > 0.003)
            & (error(xyz, k, a) < 1)
            & (error(right, k2, b) < 1)
        )
    return project(xyz[mask], np.eye(4), k, gray.shape)


def posed(root, source, limit):
    rows = list(views(root, source))
    count = min(len(rows), limit or len(rows))
    if count < 2:
        raise ValueError("Triangulation requires at least two calibrated views")

    @lru_cache(maxsize=5)
    def load(i):
        path, (w, h), k, dist, pose = rows[i]
        rgb = image(path)
        if rgb.shape[:2] != (h, w):
            raise ValueError(f"Calibration size mismatch for {path}")
        if w > 960:
            size = (960, round(960 * h / w))
            rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
            k = np.diag([size[0] / w, size[1] / h, 1]) @ k
        if dist is not None:
            rgb = cv2.undistort(rgb, k, dist)
        return rgb, k, pose, cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    def frames():
        gap = min(3, len(rows) // 2)
        for i in range(count):
            first = load(i)
            z = triangulate(first, load(i + gap if i + gap < len(rows) else i - gap))
            yield frame(first[0], z, first[1], first[2])

    return frames(), count
