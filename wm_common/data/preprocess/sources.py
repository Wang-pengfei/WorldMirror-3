"""Readers for one trajectory or one camera of a public RGB-D source."""

import ast
import csv
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from wm_common.data.reader import mask_depth_edges
from .pack import image, publish

LIDAR = {"card", "dsec", "waymo_v2", "pandaset", "a2d2", "ddad"}


def frame(rgb, z, k, pose):
    if isinstance(rgb, Path):
        rgb = image(rgb)
    z = np.asarray(z, dtype=np.float32)
    z[~np.isfinite(z)] = 0
    return {"rgb": rgb, "depth_m": z, "K": k, "c2w": pose}


def exr(path):
    z = image(path, cv2.IMREAD_UNCHANGED)
    return (z if z.ndim == 2 else z[:, :, 0]).astype(np.float32)


def vkitti(root, limit, camera):
    cam = int(camera or 0)

    def rows(name):
        data = np.loadtxt(root / name, skiprows=1, ndmin=2)
        return {int(row[0]): row[2:] for row in data if row[1] == cam}

    ks = rows("intrinsic.txt")
    poses = rows("extrinsic.txt")
    ids = sorted(poses)[:limit]

    def frames():
        for i in ids:
            fx, fy, x, y = ks[i]
            rgb = root / f"frames/rgb/Camera_{cam}/rgb_{i:05d}.jpg"
            z = image(root / f"frames/depth/Camera_{cam}/depth_{i:05d}.png", cv2.IMREAD_UNCHANGED)
            if z.dtype != np.uint16:
                raise ValueError("Expected centimetre uint16 PNG")
            z = z.astype(np.float32) / 100
            z[z >= 655] = -1
            yield frame(
                rgb, z, [[fx, 0, x], [0, fy, y], [0, 0, 1]], np.linalg.inv(poses[i].reshape(4, 4))
            )

    return frames(), len(ids)


def matrixcity(root, limit):
    data = json.loads((root / "transforms_train.json").read_text())
    k = [[data["fl_x"], 0, data["cx"]], [0, data["fl_y"], data["cy"]], [0, 0, 1]]
    records = data["frames"][:limit]

    def frames():
        for row in records:
            name = Path(row["file_path"])
            folder = name.parent.name
            rgb = root / folder / name.name
            z = exr(root / (folder + "_depth") / (name.stem + ".exr"))
            sky = z == 65504
            z[sky | ~np.isfinite(z)] = 0
            z /= 100
            mask_depth_edges(z, 0.05)
            if np.any(z > 0):
                z[z > np.percentile(z[z > 0], 98)] = 0
            z[sky] = -1
            pose = np.asarray(row["transform_matrix"]) @ np.diag([1, -1, -1, 1])
            pose[:3, 3] *= 100
            yield frame(rgb, z, k, pose)

    return frames(), len(records)


def mvs_synth(root, path):
    meta = json.loads((root / "poses" / (path.stem + ".json")).read_text())
    k = [[meta["f_x"], 0, meta["c_x"]], [0, meta["f_y"], meta["c_y"]], [0, 0, 1]]
    z = exr(root / "depths" / (path.stem + ".exr"))
    pose = np.linalg.inv(meta["extrinsic"])[[1, 0, 2, 3]].astype(np.float32)
    # MVS-Synth world coordinates and depth are both in decimetres.
    pose[:3, 3] /= 10
    return frame(path, z / 10, k, pose)


def blended(root, path):
    base = path.stem
    cam = root / "cams" / (base + "_cam.txt")
    pose = np.linalg.inv(np.loadtxt(cam, skiprows=1, max_rows=4))
    k = np.loadtxt(cam, skiprows=7, max_rows=3)
    z = image(root / "rendered_depth_maps" / (base + ".pfm"), cv2.IMREAD_UNCHANGED)
    mask_depth_edges(z, 0.1)
    return frame(path, z, k, pose)


def scannet(root, path):
    z = image(root / "depth" / (path.stem + ".png"), cv2.IMREAD_UNCHANGED)
    with np.load(root / "cam" / (path.stem + ".npz")) as cam:
        return frame(path, z.astype(np.float32) / 1000, cam["intrinsics"], cam["pose"])


def scannetpp(root, limit, camera):
    with np.load(root / "new_scene_metadata.npz") as a:
        names, poses, k = a["images"], a["trajectories"], a["intrinsics"]
    ids = [i for i, n in enumerate(names) if ("DSC" in n) == (camera == "dslr")][:limit]

    def frames():
        for i in ids:
            base = Path(names[i]).name
            z = image(root / "depth" / (base + ".png"), cv2.IMREAD_UNCHANGED)
            yield frame(root / "images" / (base + ".jpg"), z.astype(np.float32) / 1000, k[i], poses[i])

    return frames(), len(ids)


def sensor(root, path):
    base = path.stem.removesuffix("_rgb")
    z = np.load(root / (base + "_depth.npy"), allow_pickle=False).astype(np.float32)
    z[z < 0] = 0
    with np.load(root / (base + "_cam.npz")) as cam:
        return frame(path, z, cam["intrinsics"], cam["pose"])


def rawmantic(root, path, camera):
    prefix = path.stem.removesuffix("_rgb")
    raw = image(root / f"depth_camera_{camera}" / f"{prefix}_depth.png", cv2.IMREAD_UNCHANGED)
    if raw.dtype != np.uint8 or raw.ndim != 3 or raw.shape[2] != 4:
        raise ValueError("Expected four bytes per Rawmantic depth pixel")
    z = raw.view("<f4").reshape(raw.shape[:2]).copy()
    z[(z <= 0.001) | (z >= 10000)] = 0
    lines = (root / f"pose_camera_{camera}" / f"{prefix}_cam.txt").read_text().splitlines()
    if len(lines) < 10 or lines[0].strip() != "extrinsic":
        raise ValueError("Invalid Rawmantic camera")
    w2c = np.loadtxt(lines[1:5])
    return frame(path, z, np.loadtxt(lines[7:10]), np.linalg.inv(w2c))


def aligned_camera(source, root, path):
    stem = path.stem
    if source in ("wildrgbd", "co3d"):
        if source == "co3d":
            meta = path.with_suffix(".npz")
            depth = root / "depths" / (path.name + ".geometric.png")
        else:
            meta = root / "metadata" / (stem + ".npz")
            depth = root / "depth" / (stem + ".png")
        with np.load(meta) as cam:
            scale = cam["maximum_depth"].item() / 65535 if source == "co3d" else 0.001
            z = image(depth, cv2.IMREAD_UNCHANGED).astype(np.float32) * scale
            return frame(path, z, cam["camera_intrinsics"], cam["camera_pose"])
    z = np.load(root / "depth" / (stem + ".npy")).astype(np.float32)
    if source == "mapfree":
        sky = image(root / "sky_mask" / (stem + ".jpg"), cv2.IMREAD_GRAYSCALE)
        z[(~np.isfinite(z)) | (z < 0) | (z > 25)] = 0
        z[sky >= 127] = -1
        if (z > 0).any():
            limit = np.percentile(z[z > 0], 98)
            mask_depth_edges(z, 0.02)
            z[z > limit] = 0
    if source == "pointodyssey":
        z[z > 1000] = 0
    with np.load(root / "cam" / (stem + ".npz")) as cam:
        return frame(path, z, cam["intrinsic" if source == "mapfree" else "intrinsics"], cam["pose"])


def game_depth(path):
    d = image(path, cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535
    z = d / (1000 - 999 * d) / 0.004
    z[(d < 0.0015) | (d > 65500 / 65535)] = 0
    return z


def omnigame(root, path):
    z = game_depth(root / "depth/cam_0" / path.name)
    with np.load(root / "camera/cam_0" / (path.stem + ".npz")) as cam:
        return frame(path, z, cam["intrinsic"], cam["camera_pose"])


def convert_folder(source, folder, output, limit, camera):
    if source == "omnigame" and (folder / "split_info.json").exists():
        from .omniworld import game

        return publish(source, output, {None: game(folder, limit, camera)}, relative=True)
    if source == "droid" and (folder / "trajectory.h5").exists():
        from .omniworld import droid

        return publish(source, output, {None: droid(folder, limit, camera)})
    if camera and source not in (
        "vkitti2",
        "scannetpp_dslr_iphone",
        "holo360d",
        "behavior1k",
        "rawmantic",
    ):
        raise ValueError(f"Unexpected camera for {source}")
    from .raw import READERS

    if source in READERS and (folder / READERS[source][0]).exists():
        stream = READERS[source][1](folder, limit)
    elif source == "vkitti2":
        stream = vkitti(folder, limit, camera)
    elif source == "rawmantic":
        camera = camera or "left"
        if camera not in ("left", "third"):
            raise ValueError("Expected left or third")
        paths = sorted(
            (folder / f"rgb_camera_{camera}").glob("*_rgb.jpg"), key=lambda p: int(p.name.split("_")[0])
        )[:limit]
        stream = ((rawmantic(folder, p, camera) for p in paths), len(paths))
    elif source in ("co3d", "wildrgbd", "spring", "mapfree", "pointodyssey"):
        pattern = {"co3d": "images/*.jpg", "spring": "rgb/*.png"}.get(source, "rgb/*.jpg")
        paths = sorted(folder.glob(pattern))[:limit]
        stream = ((aligned_camera(source, folder, p) for p in paths), len(paths))
    elif source == "matrixcity":
        stream = matrixcity(folder, limit)
    elif source.startswith("scannetpp"):
        if camera not in (None, "dslr", "iphone"):
            raise ValueError("Expected dslr or iphone")
        if (folder / "scans").is_dir():
            from .scanpp import scanpp

            if source == "scannetpp_dslr" and camera == "iphone":
                raise ValueError("Use the mixed ScanNet++ entry for iPhone")
            stream = scanpp(folder, limit, camera or "dslr")
        else:
            stream = scannetpp(folder, limit, camera or "dslr")
    elif source == "holo360d":
        from .panorama import holo

        stream = holo(folder, limit, camera)
    elif source in ("gauuscene", "mill19", "urbanscene3d"):
        from .colmap import colmap

        stream = colmap(folder, limit)
    elif source in ("adt", "scenenet"):
        from .trajectories import adt, scenenet

        stream = (adt if source == "adt" else scenenet)(folder, limit)
    elif source == "behavior1k":
        stream = behavior(folder, limit, camera or "head")
    elif source in ("bedlam", "uavscenes", "xperience"):
        stream = {"bedlam": bedlam, "uavscenes": uav, "xperience": xperience}[source](folder, limit)
    else:
        layouts = {
            "mvs_synth": ("images/*.png", mvs_synth),
            "blendedmvs": ("blended_images/[0-9]*[0-9].jpg", blended),
            "scannet": ("color/*.jpg", scannet),
            "omnigame": ("image/cam_0/*.png", omnigame),
        }
        if source in LIDAR | {"gtasfm", "hypersim"}:
            paths = sorted([*folder.glob("*_rgb.png"), *folder.glob("*_rgb.jpg")])[:limit]
            read = sensor
        elif source in layouts:
            pattern, read = layouts[source]
            paths = sorted(folder.glob(pattern))[:limit]
        else:
            raise ValueError(f"{source} needs a prepared H5 file or use pack for aligned frames")
        stream = ((read(folder, p) for p in paths), len(paths))
    publish(
        source,
        output,
        {None: stream},
        relative=source
        in ("dl3dv", "co3d", "blendedmvs", "omnigame", "mill19", "urbanscene3d", "gauuscene"),
    )


def bedlam(folder, limit):
    import OpenEXR

    seq = folder.name
    root = folder.parent
    with (root / "camera" / (seq + "_camera.csv")).open() as csvfile:
        rows = list(csv.DictReader(csvfile))
    portrait = 45 <= np.median([abs(float(r["roll"])) for r in rows]) <= 135
    rows = rows[:limit]

    def frames():
        for row in rows:
            name = Path(row["name"]).name
            rgb = image(folder / name)
            h, w = rgb.shape[:2]
            path = root / "depth" / seq / (Path(name).stem + "_depth.exr")
            raw = OpenEXR.File(str(path)).channels()["Depth"].pixels.astype(np.float32)
            z = raw / 100
            z[z > 150] = 0
            z[(raw >= 1e7) & np.isfinite(raw)] = -1
            f = float(row["focal_length"])
            k = np.array([[w * f / 36, 0, w / 2], [0, h * f / 20.25, h / 2], [0, 0, 1]])
            pose = np.eye(4)
            pose[:3, 3] = np.array([float(row[x]) for x in "xyz"]) / 100
            angles = [float(row[x]) for x in ("yaw", "pitch", "roll")]
            pose[:3, :3] = Rotation.from_euler("ZYX", angles, degrees=True).as_matrix()[:, [1, 2, 0]]
            if portrait:
                rgb, z = np.rot90(rgb, -1), np.rot90(z, -1)
                pose[:3, :3] = pose[:3, :3] @ [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]
                k = np.array([[k[1, 1], 0, h - 1 - k[1, 2]], [0, k[0, 0], k[0, 2]], [0, 0, 1]])
            yield frame(rgb, z, k, pose)

    return frames(), len(rows)


def uav_calibration(root):
    custom = root / "camera_lidar.json"
    if custom.is_file():
        return json.loads(custom.read_text())
    release = root / "calibration_results.py"
    if not release.is_file():
        return None
    # Read the release's literal tables without executing downloaded Python.
    scene = root.name.split("_", 1)[-1]
    tables = {}
    for node in ast.parse(release.read_text()).body:
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Dict):
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name):
            continue
        if target.id == "scenename_to_calibration":
            for key, value in zip(node.value.keys, node.value.values):
                if ast.literal_eval(key) == scene and isinstance(value, ast.Name) and value.id in tables:
                    return tables[value.id]
        elif target.id.endswith("_calibration"):
            tables[target.id] = ast.literal_eval(node.value)
    raise ValueError(f"No UAVScenes calibration for {root.name}")


def uav(root, limit):
    rows = json.loads((root / "sampleinfos_interpolated.json").read_text())
    cams = list(root.glob("*_CAM"))
    if len(cams) != 1:
        raise ValueError("Expected one *_CAM directory")
    params = uav_calibration(root)
    use_lidar = params is not None
    if use_lidar:
        from .driving import project

        (lidar,) = root.glob("*_LIDAR")
        k = np.asarray(params["camera_intrinsic"]).reshape(3, 3)
        rotation = np.asarray(params["camera_ext_R"]).reshape(3, 3)
        translation = np.asarray(params["camera_ext_t"])
        distortion = np.asarray(params["camera_dist_coeffs"])
        clouds = {p.name.split("_lidar")[0][5:]: p for p in lidar.glob("image*_lidar*.txt")}
    present = {p.name for p in cams[0].iterdir()}
    rows = [
        r for r in sorted(rows, key=lambda x: x["SortedImageID"]) if r["OriginalImageName"] in present
    ][:limit]

    def frames():
        for row in rows:
            name = Path(row["OriginalImageName"]).name
            rgb = image(cams[0] / name)
            if use_lidar:
                cloud = np.loadtxt(clouds[Path(name).stem], usecols=(0, 1, 2), ndmin=2)
                rgb = cv2.undistort(rgb, k, distortion)
                z = project(cloud @ rotation.T + translation, np.eye(4), k, rgb.shape[:2])
                yield frame(rgb, z, k, row["T4x4"])
                continue
            z = np.load(root / "depth_npy" / (Path(name).stem + ".npy"), allow_pickle=False)
            z = cv2.resize(z, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
            z[z < 0] = 0
            yield frame(rgb, z, row["P3x3"], row["T4x4"])

    return frames(), len(rows)


def xperience(root, limit):
    path = root / "annotation.hdf5"
    with h5py.File(path) as f:
        indices = range(
            0, min(len(f[k]) for k in ("depth/depth", "slam/quat_wxyz", "slam/trans_xyz")), 6
        )[:limit]

    def frames():
        video = cv2.VideoCapture(str(root / "stereo_left.mp4"))
        try:
            with h5py.File(path) as f:
                calib = f["calibration/cam01"]
                fx, fy, cx, cy = calib["K"][:].flatten()
                k = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
                for i in indices:
                    for _ in range(1 if i == 0 else 6):
                        if not video.grab():
                            raise ValueError(f"Missing stereo frame {i}")
                    ok, bgr = video.retrieve()
                    if not ok:
                        raise ValueError(f"Cannot decode frame {i}")
                    rgb = cv2.resize(bgr, (512, 512), interpolation=cv2.INTER_AREA)[:, :, ::-1]
                    z = f["depth/depth"][i].astype(np.float32)
                    if "depth/confidence" in f:
                        z[f["depth/confidence"][i] < 51] = 0
                    z = cv2.resize(z, (512, 512), interpolation=cv2.INTER_NEAREST)
                    z[(z > 4) | (z < 0)] = 0
                    mask_depth_edges(z, 0.04)
                    slam = np.eye(4)
                    slam[:3, :3] = Rotation.from_quat(np.roll(f["slam/quat_wxyz"][i], -1)).as_matrix()
                    slam[:3, 3] = f["slam/trans_xyz"][i]
                    yield frame(rgb, z, k, np.linalg.inv(calib["T_c0_b"][:] @ slam))
        finally:
            video.release()

    return frames(), len(indices)


def behavior(path, limit, camera):
    import av
    from pyarrow import parquet

    index = ["left_wrist", "right_wrist", "head"].index(camera)
    center, f = (360, 306.0) if index == 2 else (240, 388.6639)
    k = [[f, 0, center], [0, f, center], [0, 0, 1]]
    base = path.parents[2] / "videos" / path.parent.name
    data = parquet.ParquetFile(path)
    ids = range(0, data.metadata.num_rows, 3)[:limit]

    def video(modality):
        folder = base / f"observation.images.{modality}.{camera}"
        return av.open(str(folder / (path.stem + ".mp4")))

    def frames():
        cols = ["observation.state", "observation.cam_rel_poses"]
        with video("rgb") as rgb, video("depth") as depth:
            colors = rgb.decode(video=0)
            codes = depth.decode(video=0)
            i = -1
            for block in data.iter_batches(batch_size=64, columns=cols):
                for state, rel in zip(*block.columns, strict=True):
                    i += 1
                    color, code = next(colors), next(codes)
                    if i % 3:
                        continue
                    state = np.array(state.as_py())
                    cam = np.array(rel.as_py()).reshape(3, 7)[index]
                    robot = Rotation.from_euler("z", state[149]).as_matrix()
                    pose = np.eye(4)
                    pose[:3, :3] = robot @ Rotation.from_quat(cam[3:]).as_matrix() @ np.diag([1, -1, -1])
                    pose[:3, 3] = state[140:143] + robot @ cam[:3]
                    raw = code.reformat(format="gray16le").to_ndarray()
                    z = 3.5 * np.expm1(raw.astype(float) / 16383 * np.log(13.5 / 3.5))
                    z[z >= 9.99] = 0
                    if z.shape != (2 * center, 2 * center):
                        raise ValueError("Unexpected camera resolution")
                    yield frame(color.to_ndarray(format="rgb24"), z, k, pose)
                    if i == ids[-1]:
                        return

    return frames(), len(ids)
