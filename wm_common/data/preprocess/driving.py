"""Project calibrated scene points to single-camera metric depth."""

import gzip
import json
import pickletools
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from .pack import image
from .sources import frame


def project(points, c2w, k, shape):
    """Nearest positive camera Z wins at each pixel."""
    xyz = (points - c2w[:3, 3]) @ c2w[:3, :3]
    xyz = xyz[np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 0)]
    uv = xyz @ k[:2].T / xyz[:, 2:]
    h, w = shape
    keep = ((uv >= 0) & (uv < [w, h])).all(axis=1)
    u, v = uv[keep].astype(int).T
    z = np.full(shape, np.inf, np.float32)
    np.minimum.at(z, (v, u), xyz[keep, 2])
    z[~np.isfinite(z)] = 0
    return z


def pose(q, t):
    out = np.eye(4)
    out[:3, :3] = Rotation.from_quat(q).as_matrix()
    out[:3, 3] = t
    return out


def pinhole(d):
    return np.array([[d["fx"], 0, d["cx"]], [0, d["fy"], d["cy"]], [0, 0, 1.0]])


def ddad(root, limit, camera):
    camera = camera or "CAMERA_01"
    (scene,) = root.glob("scene_*.json")
    (calibration,) = (root / "calibration").glob("*.json")
    config = json.loads(calibration.read_text())
    k = pinhole(config["intrinsics"][config["names"].index(camera)])
    data = json.loads(scene.read_text())
    readings = {item["key"]: item for item in data["data"]}
    samples = data["samples"][:limit]

    def load(d):
        path = Path(d["filename"])
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Invalid DDAD file path")
        p = d["pose"]
        return root / path, pose(
            [p["rotation"]["q" + x] for x in "xyzw"], [p["translation"][x] for x in "xyz"]
        )

    def frames():
        for sample in samples:
            if sample["calibration_key"] != calibration.stem:
                raise ValueError("Unexpected DDAD calibration")
            items = [readings[key] for key in sample["datum_keys"]]
            row = {item["id"]["name"]: item["datum"] for item in items}
            rgb, cam = load(row[camera]["image"])
            lidar, sensor = load(row["LIDAR"]["point_cloud"])
            rgb = image(rgb)
            with np.load(lidar) as f:
                z = project(f["data"][:, :3], np.linalg.solve(sensor, cam), k, rgb.shape[:2])
            yield frame(rgb, z, k, cam)

    return frames(), len(samples)


def panda_points(path):
    # Only the original [x,y,z,i,t] little-endian float64 block. Never unpickle data.
    with gzip.open(path, "rb") as f:
        data = f.read(64 * 1024**2 + 1)
    if len(data) > 64 * 1024**2:
        raise ValueError("Oversized PandaSet scan")
    labels, dims = [], []
    for op, value, offset in pickletools.genops(data):
        if op.name in ("BINUNICODE", "SHORT_BINUNICODE"):
            labels.append(value)
        if op.name in ("BININT", "BININT1", "BININT2"):
            dims.append(value)
        if op.name == "BINBYTES":
            n = len(value) // 40
            if (
                "x" not in labels
                or labels[labels.index("x") :][:6] != list("xyzitd")
                or labels[-2:] != ["f8", "<"]
                or dims[-8:-6] != [5, n]
                or not n
                or len(value) != n * 40
                or data[offset - 1] != 0x89
            ):
                raise ValueError("Unsupported PandaSet numeric block")
            return np.frombuffer(value, dtype="<f8").reshape(5, n)[:3].T
    raise ValueError("Missing PandaSet numeric block")


def pandaset(root, limit, camera):

    camera = camera or "front_camera"
    if Path(camera).name != camera or not camera.endswith("_camera"):
        raise ValueError("Invalid PandaSet camera")
    folder = root / "camera" / camera
    k = pinhole(json.loads((folder / "intrinsics.json").read_text()))
    rows = json.loads((folder / "poses.json").read_text())[:limit]

    def frames():
        for i, row in enumerate(rows):
            rgb = image(folder / f"{i:02d}.jpg")
            cam = pose([row["heading"][x] for x in "xyzw"], [row["position"][x] for x in "xyz"])
            points = panda_points(root / "lidar" / f"{i:02d}.pkl.gz")
            z = project(points, cam, k, rgb.shape[:2])
            yield frame(rgb, z, k, cam)

    return frames(), len(rows)


def kitscenes(root, limit, camera):
    try:
        from kitscenes.constants import CAMERA_NAMES, LIDAR_NAMES
        from kitscenes.poses import load_ego_poses
        from kitscenes.sensors import SensorDataLoader
    except ModuleNotFoundError as exc:
        if exc.name not in {"kitscenes", "kitscenes.constants", "kitscenes.poses", "kitscenes.sensors"}:
            raise
        raise ImportError(
            "Raw KITScenes conversion requires the KITScenes v1 Python SDK, "
            "installed separately from the all extra. See docs/en/datasets.md. "
            "Reading converted H5 files does not require this SDK."
        ) from exc

    camera = camera or "camera_base_front_center"
    if camera not in CAMERA_NAMES:
        raise ValueError("Unknown KITScenes camera")
    loader = SensorDataLoader(root)
    poses = load_ego_poses(root)
    calib = loader.get_camera_calibration(camera)
    count = len(loader.get_reference_timestamps()[:limit])

    def frames():
        for i in range(count):
            rgb = loader.get_camera_image(camera, i)
            h, w = rgb.shape[:2]
            width = min(1280, w)
            height = round(h * width / w)
            k = np.diag([width / w, height / h, 1]) @ calib.intrinsic
            rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
            points = []
            for name in LIDAR_NAMES:
                cloud = loader.get_lidar_sweep(name, i).points
                points.append(np.column_stack([cloud[axis] for axis in "xyz"]))
            z = project(np.concatenate(points), calib.extrinsic, k, (height, width))
            cam = pose(poses[i].rotation, poses[i].translation) @ calib.extrinsic
            yield frame(rgb, z, k, cam)

    return frames(), count


def gtasfm(path, limit):
    with h5py.File(path) as f:
        ids = sorted(int(k[6:]) for k in f if k.startswith("image_"))[:limit]

    def frames():
        with h5py.File(path) as f:
            for i in ids:
                bgr = cv2.imdecode(f[f"image_{i}"][:], cv2.IMREAD_COLOR)
                z = f[f"depth_{i}"][:]
                z[(z < 0) | (z >= 10000)] = 0
                yield frame(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), z, f[f"K_{i}"][:], f[f"pose_{i}"][:])

    return frames(), len(ids)


def card(root, limit):
    from scipy.spatial.transform import Slerp

    meta = json.loads((root / "export/output.laz.trajectory.json").read_text())
    cam = meta["camera_infos"]["cam_1"]
    if cam["is_fisheye"]:
        raise ValueError("Expected rectilinear CARD cam_1")
    k = pinhole(cam)
    dist = np.asarray(cam["dist_coeffs"])
    ex = np.array(meta["sensor_to_trajectory_poses"]["cam_1"])
    extrinsic = pose(ex[[4, 5, 6, 3]], ex[:3])
    times, poses = zip(*meta["trajectory_poses"])
    rows = np.asarray(poses)
    rotation = Slerp(times, Rotation.from_quat(rows[:, [4, 5, 6, 3]]))
    files = sorted((root / "agg_depth/cam_1").glob("cam_1_*.npz"), key=lambda p: int(p.stem[6:]))[:limit]

    def frames():
        for path in files:
            t = int(path.stem[6:]) * cam["timestamp_scale"] + cam["timestamp_offset"]
            world = np.eye(4)
            world[:3, :3] = rotation(t).as_matrix()
            world[:3, 3] = [np.interp(t, times, axis) for axis in rows[:, :3].T]
            rgb = image(root / "img/cam_1" / (path.stem + ".jpg"))
            rgb = cv2.undistort(rgb, k, dist)
            with np.load(path) as points:
                z = project(points["pts_cam"], np.eye(4), k, rgb.shape[:2])
            yield frame(rgb, z, k, world @ extrinsic)

    return frames(), len(files)


def dsec(root, limit, estimate=False):
    import yaml

    from .convert import u16

    calib = yaml.safe_load((root / "cam_to_cam.yaml").read_text())
    fx, fy, cx, cy = calib["intrinsics"]["camRect1"]["camera_matrix"]
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    q = np.asarray(calib["disparity_to_depth"]["cams_12"])
    rect = np.eye(4)
    rect[:3, :3] = np.transpose(calib["extrinsics"]["R_rect1"])
    if not estimate:
        with np.load(root / "ego_poses.npz") as data:
            poses = dict(zip(data["frame_indices"], data["pose"], strict=True))
    paths = sorted((root / "disparity/image").glob("*.png"))[:limit]

    def frames():
        for path in paths:
            d = u16(path).astype(np.float32) / 256
            z = np.divide(q[2, 3], q[3, 2] * d + q[3, 3], out=np.zeros_like(d), where=d > 0)
            yield frame(
                root / "images/left/rectified" / path.name,
                z,
                k,
                None if estimate else poses[int(path.stem)] @ rect,
            )

    return (odometry(frames()) if estimate else frames()), len(paths)


def a2d2(root, limit, estimate=False):
    # The supplied trajectory must refer to the vehicle frame at the camera timestamps.
    camera = json.loads((root / "cams_lidars.json").read_text())["cameras"]["front_center"]
    if not estimate:
        with np.load(root / "ego_poses.npz") as data:
            poses = dict(zip(data["frame_indices"], data["pose"], strict=True))
    view = camera["view"]
    x, y = np.array(view["x-axis"]), np.array(view["y-axis"])
    extrinsic = np.eye(4)
    extrinsic[:3, :3] = np.column_stack([-y, -np.cross(x, y), x])
    extrinsic[:3, 3] = view["origin"]
    k = np.asarray(camera["CamMatrix"])
    if camera["Lens"] != "Telecam":
        raise ValueError("Expected A2D2 front-center telecamera")
    paths = sorted((root / "camera/cam_front_center").glob("*.png"))[:limit]

    def frames():
        for path in paths:
            idx = int(path.stem.split("_")[-1])
            rgb = cv2.undistort(
                image(path),
                np.asarray(camera["CamMatrixOriginal"]),
                np.asarray(camera["Distortion"]),
                None,
                k,
            )
            name = path.stem.replace("_camera_", "_lidar_") + ".npz"
            with np.load(root / "lidar/cam_front_center" / name) as cloud:
                p = cloud["pcloud_points"][cloud["pcloud_attr.valid"]]
                z = project(p[:, [1, 2, 0]] * [-1, -1, 1], np.eye(4), k, rgb.shape[:2])
            yield frame(rgb, z, k, None if estimate else poses[idx] @ extrinsic)

    return (odometry(frames()) if estimate else frames()), len(paths)


def odometry(frames):
    """Local RGB-D odometry for short clips without a supplied trajectory."""
    previous = None
    cam = np.eye(4)
    for i, sample in enumerate(frames):
        gray = cv2.cvtColor(sample["rgb"], cv2.COLOR_RGB2GRAY)
        k = sample["K"]
        if previous is not None:
            last, z, intrinsics = previous
            mask = ((z > 0.5) & (z < 80)).astype(np.uint8)
            uv = cv2.goodFeaturesToTrack(last, 3000, 0.001, 6, mask=mask)
            if uv is None or len(uv) < 20:
                raise ValueError(f"Insufficient depth-supported tracks at frame {i}")
            xy, ok, _ = cv2.calcOpticalFlowPyrLK(last, gray, uv, None)
            back, status, _ = cv2.calcOpticalFlowPyrLK(gray, last, xy, None)
            keep = (ok & status).ravel().astype(bool) & (np.linalg.norm((uv - back)[:, 0], axis=1) < 1)
            pixels = uv[keep, 0].astype(int)
            if len(pixels) < 20:
                raise ValueError(f"Insufficient consistent tracks at frame {i}")
            u, v = pixels.T
            xyz = np.column_stack([pixels, np.ones(len(u))]) @ np.linalg.inv(intrinsics).T
            xyz *= z[v, u, None]
            ok, r, t, inliers = cv2.solvePnPRansac(xyz, xy[keep, 0], k, None, reprojectionError=2.0)
            if not ok or len(inliers) < max(15, len(pixels) * 0.25):
                raise ValueError(f"Unreliable RGB-D pose at frame {i}")
            relative = np.eye(4)
            relative[:3, :3] = cv2.Rodrigues(r)[0]
            relative[:3, 3] = t[:, 0]
            cam = cam @ np.linalg.inv(relative)
        sample["c2w"] = cam
        previous = gray, sample["depth_m"], k
        yield sample
