"""Read distribution files before the aligned-directory stage."""

import csv
import gzip
import json

import h5py
import numpy as np

from .convert import u16
from .posed import posed
from .sources import frame


def hypersim(root, limit):
    # Pass the camera directory under _detail. The preview has the same rays as the distance map.
    scene = root.parent.parent
    base = scene / "images" / ("scene_" + root.name)
    with (root.parent / "metadata_scene.csv").open() as f:
        scale = float(dict(csv.reader(f))["meters_per_asset_unit"])

    def read(name):
        with h5py.File(root / f"camera_keyframe_{name}.hdf5") as f:
            return f["dataset"][:]

    ids, rotations, positions = map(read, ("frame_indices", "orientations", "positions"))

    # Some sequences omit rendered frames. Retain the original keyframe IDs.
    rows = []
    for i, r, p in zip(ids, rotations, positions, strict=True):
        stem = f"frame.{int(i):04d}"
        rgb = base.with_name(base.name + "_final_preview") / (stem + ".tonemap.jpg")
        depth = base.with_name(base.name + "_geometry_hdf5") / (stem + ".depth_meters.hdf5")
        if rgb.exists() and depth.exists():
            rows.append((rgb, depth, r, p))
            if len(rows) == limit:
                break

    def frames():
        for rgb, depth, r, p in rows:
            with h5py.File(depth) as f:
                distance = f["dataset"][:].astype(np.float32)
            h, w = distance.shape
            if (h, w) != (768, 1024):
                raise ValueError("Expected standard 1024x768 Hypersim calibration")
            focal = 886.81
            y, x = np.ogrid[:h, :w]
            z = distance / np.sqrt(1 + ((x + 0.5 - w / 2) ** 2 + (y + 0.5 - h / 2) ** 2) / focal**2)
            pose = np.eye(4)
            pose[:3, :3] = r @ np.diag([1, -1, -1])
            pose[:3, 3] = p * scale
            yield frame(rgb, z, np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]]), pose)

    return frames(), len(rows)


def pointodyssey(root, limit):
    with np.load(root / "anno.npz") as annotations:
        intrinsics = annotations["intrinsics"][:limit]
        extrinsics = annotations["extrinsics"][:limit]

    def frames():
        for i, (k, w2c) in enumerate(zip(intrinsics, extrinsics, strict=True)):
            z = u16(root / "depths" / f"depth_{i:05d}.png").astype(np.float32) * (1000 / 65535)
            yield frame(root / "rgbs" / f"rgb_{i:05d}.jpg", z, k, np.linalg.inv(w2c.astype(float)))

    return frames(), len(intrinsics)


def spring(root, limit):
    intrinsics, extrinsics = [
        np.loadtxt(root / "cam_data" / f"{name}.txt", ndmin=2, max_rows=limit)
        for name in ("intrinsics", "extrinsics")
    ]

    def frames():
        for i, (params, transform) in enumerate(zip(intrinsics, extrinsics, strict=True), 1):
            fx, fy, cx, cy = params
            k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
            with h5py.File(root / "disp1_left" / f"disp1_left_{i:04d}.dsp5") as f:
                # Double-resolution annotation grid, disparity expressed in RGB pixels.
                disparity = f["disparity"][::2, ::2].astype(np.float32)
            z = np.divide(fx * 0.065, disparity, out=np.zeros_like(disparity), where=disparity > 0)
            yield frame(
                root / "frame_left" / f"frame_left_{i:04d}.png",
                z,
                k,
                np.linalg.inv(transform.reshape(4, 4)),
            )

    return frames(), len(intrinsics)


def wildrgbd(root, limit):
    k = np.array(json.loads((root / "metadata").read_text())["K"]).reshape(3, 3).T
    rows = np.loadtxt(root / "cam_poses.txt", max_rows=limit, ndmin=2)

    def frames():
        for row in rows:
            name = f"{int(row[0]):05d}.png"
            z = u16(root / "depth" / name).astype(np.float32) / 1000
            yield frame(root / "rgb" / name, z, k, row[1:].reshape(4, 4))

    return frames(), len(rows)


def co3d(root, limit):
    with gzip.open(root.parent / "frame_annotations.jgz", "rt") as f:
        rows = sorted(
            (r for r in json.load(f) if r["sequence_name"] == root.name), key=lambda r: r["frame_number"]
        )[:limit]

    def frames():
        for row in rows:
            stem = f"frame{row['frame_number']:06d}"
            cam = row["viewpoint"]
            if cam["intrinsics_format"] != "ndc_isotropic":
                raise ValueError("Expected CO3Dv2 isotropic NDC intrinsics")
            h, w = row["image"]["size"]
            scale = min(h, w) / 2
            k = np.diag([*np.multiply(cam["focal_length"], scale), 1.0])
            k[:2, 2] = np.array([w, h]) / 2 - np.multiply(cam["principal_point"], scale)
            w2c = np.eye(4)
            w2c[:3, :3] = np.transpose(cam["R"])
            w2c[:3, 3] = cam["T"]
            w2c[:2] *= -1
            z = u16(root / "depths" / (stem + ".jpg.geometric.png")).view(np.float16).astype(np.float32)
            z *= row["depth"]["scale_adjustment"]
            z[z < 0] = 0
            yield frame(root / "images" / (stem + ".jpg"), z, k, np.linalg.inv(w2c))

    return frames(), len(rows)


READERS = {
    "dl3dv": ("transforms.json", lambda root, limit: posed(root, "dl3dv", limit)),
    "mapfree": ("../poses.txt", lambda root, limit: posed(root, "mapfree", limit)),
    "hypersim": ("camera_keyframe_positions.hdf5", hypersim),
    "pointodyssey": ("anno.npz", pointodyssey),
    "spring": ("cam_data", spring),
    "wildrgbd": ("cam_poses.txt", wildrgbd),
    "co3d": ("../frame_annotations.jgz", co3d),
}
