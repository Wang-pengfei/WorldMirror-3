"""Convert a single source trajectory directly to native-resolution training H5."""

import argparse
from itertools import chain
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from .pack import image, publish
from wm_common.data.sampling import SOURCES
from wm_common.data.storage.schema import DIRECTIONS, LEGACY_DIRECT


def u16(path):
    data = image(path, cv2.IMREAD_UNCHANGED)
    if data.ndim != 2 or data.dtype != np.uint16:
        raise ValueError(f"Expected single-channel uint16 at {path}")
    return data


def ase(root, limit):
    from .ase import K, poses, projection, rectify

    if (root / "trajectory.csv").is_file():
        transforms = poses(root / "trajectory.csv", limit)

        def raw():
            coords, ray = projection()
            for idx, pose in enumerate(transforms):
                rgb = image(root / f"rgb/vignette{idx:07d}.jpg")
                depth = u16(root / f"depth/depth{idx:07d}.png")
                color, z = rectify(rgb, depth, coords, ray)
                yield {"rgb": color, "depth_m": clean_ase(z), "K": K, "c2w": pose}

        return raw(), len(transforms)

    k = np.loadtxt(root / "intrinsic/intrinsic_color.txt")[:3, :3]
    paths = sorted((root / "color").glob("*.jpg"))[:limit]

    def frames():
        for path in paths:
            z = clean_ase(u16(root / "depth" / (path.stem + ".png")))
            pose = np.loadtxt(root / "pose" / (path.stem + ".txt"))
            yield {"rgb": image(path), "depth_m": z, "K": k, "c2w": pose}

    return frames(), len(paths)


def clean_ase(mm):
    z = mm.astype(np.float32) / 1000
    span = cv2.dilate(z, None) - cv2.erode(z, None)
    z[(z > 20) | (span > 0.1 * z)] = 0
    return z


def ned_pose(position, xyzw):
    pose = np.eye(4)
    # Optical right, down, forward are body Y, Z, X respectively.
    pose[:3, :3] = Rotation.from_quat(xyzw).as_matrix()[:, [1, 2, 0]]
    pose[:3, 3] = position
    return pose


def midair(root, limit):
    # root is the trajectory under color_left.
    weather = root.parent.parent
    images = root / "frames" if (root / "frames").is_dir() else root
    depths = weather / "depth" / root.name
    if (depths / "frames").is_dir():
        depths /= "frames"
    sensor = weather / "sensor_records.hdf5"
    if not sensor.is_file():
        sensor = weather / "sensor_records/sensor_records.hdf5"
    paths = sorted(images.glob("*.JPEG"))[:limit]
    k = np.array([[512, 0, 512], [0, 512, 512], [0, 0, 1]])

    def frames():
        y, x = np.ogrid[-512:512, -512:512]
        factor = np.sqrt(1 + (x * x + y * y).astype(np.float32) / 512**2)
        with h5py.File(sensor, "r") as f:
            gt = f[root.name]["groundtruth"]
            for path in paths:
                idx = 4 * int(path.stem)
                if idx < 0 or idx >= min(len(gt["position"]), len(gt["attitude"])):
                    raise ValueError(f"Missing ground truth for {path}")
                pose = ned_pose(gt["position"][idx], gt["attitude"][idx][[1, 2, 3, 0]])
                ray = u16(depths / (path.stem + ".PNG")).view(np.float16).astype(np.float32)
                if ray.shape != factor.shape:
                    raise ValueError("Expected MidAir 1024x1024")
                z = np.where((ray > 0) & (ray < 60000), ray / factor, 0)
                z[z >= 1000] = -1
                yield {"rgb": image(path), "depth_m": z, "K": k, "c2w": pose}

    return frames(), len(paths)


def sky(z, cutoff):
    z[z >= cutoff] = -1
    z[~np.isfinite(z)] = 0
    return z


def tartan(source, root, limit, camera, *, start=0):
    v1 = source == "tartanair"
    ground = source == "tartanground"
    cams = ["lcam_" + d for d in DIRECTIONS] if ground else ["left" if v1 else camera]
    cutoff = {"tartanair": 10000, "tartanair_v2": 2000, "tartanground": 1000}[source]
    height = 480 if v1 else 640
    k = np.array([[320, 0, 320], [0, 320, height / 2], [0, 0, 1]])
    if not ground and (root / "000000_cam.npz").is_file():
        if camera != "lcam_front":
            raise ValueError("Pre-aligned trajectories already select one camera")
        paths = sorted(root.glob("*_rgb.png"))[start:][:limit]

        def aligned():
            for path in paths:
                stem = path.name.removesuffix("_rgb.png")
                z = np.load(root / (stem + "_depth.npy"), allow_pickle=False).astype(np.float32)
                with np.load(root / (stem + "_cam.npz"), allow_pickle=False) as cam:
                    yield {
                        "rgb": image(path),
                        "depth_m": sky(z, cutoff),
                        "K": cam["camera_intrinsics"],
                        "c2w": cam["camera_pose"],
                    }

        return aligned(), len(paths)

    meta = root / "metadata" if ground and (root / "metadata").is_dir() else root
    poses = [np.loadtxt(meta / f"pose_{cam}.txt", ndmin=2, skiprows=start, max_rows=limit) for cam in cams]
    count = len(poses[0])
    if any(p.shape != (count, 7) for p in poses):
        raise ValueError("Expected aligned N x 7 camera poses")

    def stream(cam, rows):
        rgb = root / ("image_" + cam)
        depth = root / ("depth_" + cam)
        if ground:
            if (rgb / rgb.name).is_dir():
                rgb /= rgb.name
            if (depth / depth.name).is_dir():
                depth /= depth.name
        for i, row in enumerate(rows, start=start):
            stem = f"{i:06d}_{cam}"
            if v1:
                z = np.load(depth / (stem + "_depth.npy"), allow_pickle=False).astype(np.float32)
            else:
                data = image(depth / (stem + "_depth.png"), cv2.IMREAD_UNCHANGED)
                if data.dtype != np.uint8 or data.shape != (height, 640, 4):
                    raise ValueError("Expected four-byte packed float32 PNG")
                z = data.view("<f4").squeeze(-1)
            if z.shape != (height, 640):
                raise ValueError(f"Unexpected depth shape {z.shape}")
            yield {
                "rgb": image(rgb / (stem + ".png")),
                "depth_m": sky(z, cutoff),
                "K": k,
                "c2w": ned_pose(row[:3], row[3:]),
            }

    return chain.from_iterable(stream(c, p) for c, p in zip(cams, poses, strict=True)), count * len(cams)


def convert(source, folder, output, limit=None, camera=None, *, estimate_poses=False):
    if estimate_poses and (source not in ("a2d2", "dsec") or not folder.is_dir() or camera):
        raise ValueError("Pose estimation requires a raw A2D2 or DSEC directory")
    if limit is not None and limit < 1:
        raise ValueError("Limit must be positive")
    if source not in LEGACY_DIRECT:
        if source == "waymo_v2" and folder.suffix == ".parquet":
            from .waymo import waymo

            if camera or folder.parent.name != "camera_image":
                raise ValueError("Expected the front view from camera_image/<segment>.parquet")
            return publish(source, output, {None: waymo(folder, limit)})
        if source in ("ddad", "pandaset", "kitscenes", "gtasfm", "card", "a2d2", "dsec"):
            from . import driving

            marker = {"card": "agg_depth", "a2d2": "cams_lidars.json", "dsec": "cam_to_cam.yaml"}
            if estimate_poses:
                stream = getattr(driving, source)(folder, limit, estimate=True)
                return publish(source, output, {None: stream})
            if source in marker and (folder / marker[source]).exists():
                if camera:
                    raise ValueError("This raw input uses a fixed camera")
                return publish(source, output, {None: getattr(driving, source)(folder, limit)})
            if source == "gtasfm" and folder.suffix == ".hdf5":
                if camera:
                    raise ValueError("Expected a single GTASfM stream")
                return publish(source, output, {None: driving.gtasfm(folder, limit)})
            markers = {"ddad": "calibration", "pandaset": "lidar", "kitscenes": "poses.txt"}
            if source in markers and (folder / markers[source]).exists():
                stream = getattr(driving, source)(folder, limit, camera)
                return publish(source, output, {None: stream})
        if source == "scannet" and folder.suffix == ".sens":
            from .sens import sens

            if camera:
                raise ValueError("ScanNet uses one calibrated stream")
            return publish(source, output, {None: sens(folder, limit)})
        if source == "panocarla" and folder.is_file():
            with h5py.File(folder, "r") as f:
                if "seg" in f:
                    from .panorama import carla

                    return publish(source, output, {None: carla(f, limit, camera)})
        if folder.is_file() and folder.suffix != ".parquet":
            from .import_h5 import import_h5

            return import_h5(source, folder, output, limit, camera)
        from .sources import convert_folder

        return convert_folder(source, folder, output, limit, camera)
    if camera and source != "tartanair_v2":
        raise ValueError("--camera applies only to TartanAir v2")
    if camera and camera not in [f"{side}cam_{d}" for side in "lr" for d in DIRECTIONS]:
        raise ValueError("Invalid TartanAir v2 camera")
    if source == "kitti360":
        from .kitti360 import kitti360

        streams = kitti360(folder, limit)
    elif source in ("ase", "midair"):
        streams = {None: (ase if source == "ase" else midair)(folder, limit)}
    else:
        streams = {None: tartan(source, folder, limit, camera or "lcam_front")}
    publish(source, output, streams, sparse=source == "kitti360")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=[x[0] for x in SOURCES.values()])
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, help="Maximum frames per camera or direction")
    parser.add_argument("--camera", help="Select one source camera or panorama face")
    parser.add_argument(
        "--estimate-poses",
        action="store_true",
        help="Estimate short A2D2 or DSEC camera tracks from RGB-D instead of ego_poses.npz",
    )
    args = parser.parse_args(argv)
    convert(**vars(args))
    print(args.output)
