"""Project raw KITTI-360 Velodyne scans into the two rectified cameras."""

import numpy as np

from .pack import image


def fields(path):
    result = {}
    for line in path.read_text().splitlines():
        key, sep, data = line.partition(":")
        if sep and key.startswith(("image_", "P_rect_", "R_rect_")):
            result[key] = np.array(data.split(), float).reshape(3, -1)
    return result


def rigid(rows):
    return np.vstack([rows, [0, 0, 0, 1]])


def project(points, transform, k, shape):
    xyz = points[:, :3] @ transform[:3, :3].T + transform[:3, 3]
    xyz = xyz[(xyz[:, 2] > 0.1) & (xyz[:, 2] < 80)]
    pixels = xyz @ k.T
    u, v = (pixels[:, :2] / pixels[:, 2:]).T
    h, w = shape
    keep = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    z = np.full(shape, np.inf, np.float32)
    np.minimum.at(z, (v[keep].astype(int), u[keep].astype(int)), xyz[keep, 2])
    z[np.isinf(z)] = 0
    return z


def kitti360(folder, limit):
    drive = folder.name
    root = folder.parent.parent
    calib = root / "calibration"
    if (calib / "calibration").is_dir():
        calib /= "calibration"
    extr = fields(calib / "calib_cam_to_pose.txt")
    intr = fields(calib / "perspective.txt")
    velo = rigid(np.loadtxt(calib / "calib_cam_to_velo.txt").reshape(3, 4))
    system_from_velo = rigid(extr["image_00"]) @ np.linalg.inv(velo)
    rows = np.loadtxt(folder / "poses.txt", ndmin=2, max_rows=limit)
    if rows.shape[1] != 13 or not np.all(np.diff(rows[:, 0]) > 0) or np.any(rows[:, 0] % 1):
        raise ValueError("Expected increasing integer KITTI-360 frame IDs and 3x4 poses")
    if (root / "KITTI-360").is_dir():
        root /= "KITTI-360"

    def frames(i):
        cam = f"image_{i:02d}"
        k = intr[f"P_rect_{i:02d}"][:, :3].astype(np.float32)
        rect = np.eye(4)
        rect[:3, :3] = intr[f"R_rect_{i:02d}"]
        system_from_cam = rigid(extr[cam]) @ np.linalg.inv(rect)
        cam_from_velo = np.linalg.inv(system_from_cam) @ system_from_velo
        images = root / "data_2d_raw"
        scans = root / "data_3d_raw"
        if (images / "perspective").is_dir():
            images = images / "perspective" / f"{drive}_{cam}"
        if (scans / "velodyne").is_dir():
            scans = scans / "velodyne" / f"{drive}_velodyne"
        for row in rows:
            idx = int(row[0])
            rgb = image(images / drive / cam / "data_rect" / f"{idx:010d}.png")
            path = scans / drive / "velodyne_points/data" / f"{idx:010d}.bin"
            points = np.fromfile(path, dtype="<f4").reshape(-1, 4)
            z = project(points, cam_from_velo, k, rgb.shape[:2])
            # Packed per-camera upper crop for sparse LiDAR supervision.
            z[: round((0.418, 0.416)[i] * len(z))] = 0
            pose = rigid(row[1:].reshape(3, 4)) @ system_from_cam
            yield {"rgb": rgb, "depth_m": z, "K": k, "c2w": pose, "frame_idx": idx}

    return {f"cam{i}": (frames(i), len(rows)) for i in (0, 1)}
