"""One perspective stream from an equirectangular sequence with radial depth."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from wm_common.data.reader import mask_depth_edges
from .pack import image


def render(records, size, camera):
    mode, _, idx = (camera or "cube:0").partition(":")
    if mode != "cube" or idx not in ["0", "1", "2", "3", "4", "5"]:
        raise ValueError("Raw panoramas require cube:0 through cube:5")
    face = int(idx)
    forward = np.eye(3)[face // 2] * (-1) ** face
    up = np.array([0, 0, 1]) if face < 4 else np.array([0, (-1) ** face, 0])
    rotation = np.eye(4)
    rotation[:3, :3] = np.stack([np.cross(forward, up), -up, forward], axis=1)
    center = size / 2
    focal = center / np.tan(np.deg2rad(47.5))
    k = np.array([[focal, 0, center], [0, focal, center], [0, 0, 1]])
    y, x = (np.indices((size, size)) + 0.5 - center) / focal
    ray = np.stack([x, y, np.ones_like(x)], -1) @ rotation[:3, :3].T
    distance = np.linalg.norm(ray, axis=-1)
    u = (-np.arctan2(ray[:, :, 1], ray[:, :, 0]) / (2 * np.pi)) % 1
    v = np.arccos(ray[:, :, 2] / distance) / np.pi
    for i, (rgb, radial, pose, sky) in enumerate(records):
        if i == 0:
            origin = np.linalg.inv(pose)
        h, w = rgb.shape[:2]
        if radial.shape != (h, w) or w != 2 * h:
            raise ValueError("Expected co-registered 2:1 panorama")
        maps = ((u * w - 0.5).astype("f"), (v * h - 0.5).astype("f"))
        color = cv2.remap(rgb, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        z = (
            cv2.remap(radial.astype("f"), *maps, cv2.INTER_NEAREST, borderMode=cv2.BORDER_WRAP)
            / distance
        )
        z[(~np.isfinite(z)) | (z <= 0) | (z >= (100 if sky is None else 300))] = 0
        if sky is not None:
            mask = cv2.remap(sky.astype("u1"), *maps, cv2.INTER_NEAREST, borderMode=cv2.BORDER_WRAP)
            z[mask > 0] = -1
        else:
            mask_depth_edges(z, 0.1)
        yield {"rgb": color, "depth_m": z, "K": k, "c2w": origin @ pose @ rotation}


def carla(file, limit, camera):
    ids = range(0, len(file["rgb"]), 2)[:limit]

    def records():
        for i in ids:
            x, y, z, yaw = file["poses"][i]
            pose = np.eye(4)
            pose[:3, 3] = [x, -y, z]
            pose[:3, :3] = Rotation.from_euler("z", 180 - yaw, degrees=True).as_matrix()
            yield file["rgb"][i], file["depth"][i].squeeze(), pose, file["seg"][i].squeeze() == 11

    return render(records(), 600, camera), len(ids)


def holo(root, limit, camera):
    rows = (root / "poses/pose.txt").read_text().splitlines()[1::2][:limit]

    def records():
        for row in rows:
            name, *values = row.split()
            if "/" in name:
                raise ValueError("Expected image basename")
            pose = np.eye(4)
            pose[:3, 3] = values[:3]
            pose[:3, :3] = np.array(values[3:], float).reshape(3, 3).T
            rgb = image(root / "rgb" / name)
            radial = image((root / "depth/mesh_depth" / name).with_suffix(".exr"), cv2.IMREAD_ANYDEPTH)
            radial[image(root / "mask" / name, cv2.IMREAD_GRAYSCALE) < 128] = 0
            yield rgb, radial, pose, None

    return render(records(), 720, camera), len(rows)
