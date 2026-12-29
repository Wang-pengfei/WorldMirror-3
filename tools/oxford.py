"""Prepare Oxford Spires images and camera poses for the 10 benchmark sequences.

Adapted from Robbyant/LingBot-Map (Apache-2.0, see LICENSE):
https://github.com/Robbyant/lingbot-map/blob/682302ebce88f523bf01a99572ea0b8fa0f9a178/preprocess/oxford.py
This CPU-only version keeps the image-only path and fixes the evaluation settings.
"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from tqdm import tqdm
import yaml

MAX_FRAMES = 3840
MAX_TIME_GAP = 0.1  # seconds
PROCESS_SCENE = [
    "2024-03-12-keble-college-02",
    "2024-03-12-keble-college-03",
    "2024-03-12-keble-college-04",
    "2024-03-12-keble-college-05",
    "2024-03-13-observatory-quarter-01",
    "2024-03-13-observatory-quarter-02",
    "2024-03-18-christ-church-02",
    "2024-03-18-christ-church-03",
    "2024-03-18-christ-church-05",
    "2024-05-20-bodleian-library-02",
]


def calibration(root):
    camera = yaml.safe_load((root / "cam0.yaml").read_text())
    width, height = int(camera["image_width"]), int(camera["image_height"])
    matrix = camera["camera_matrix"]["data"]
    k = np.array([[matrix[0], 0, matrix[2]], [0, matrix[4], matrix[5]], [0, 0, 1]], dtype=float)
    distortion = np.array(camera["distortion_coefficients"]["data"], dtype=float)
    rectified = k.copy()
    rectified[:2, 2] = [width / 2, height / 2]
    maps = cv2.fisheye.initUndistortRectifyMap(
        k, distortion, np.eye(3), rectified, (width, height), cv2.CV_32FC1
    )
    extrinsics = yaml.safe_load((root / "cam-lidar-imu.yaml").read_text())
    camera_from_lidar = np.array(extrinsics["cam0"]["T_cam_lidar"], dtype=float).reshape(4, 4)
    # Oxford rig calibration: 180 degrees about Z and a 124 mm vertical offset.
    base_from_lidar = np.diag([-1., -1., 1., 1.])
    base_from_lidar[2, 3] = 0.124
    base_from_camera = np.linalg.inv(camera_from_lidar @ np.linalg.inv(base_from_lidar))
    intrinsics = [k[0, 0], k[1, 1], width / 2, height / 2, width, height]
    return maps, base_from_camera, intrinsics


def process(source, dest, maps, base_from_camera, intrinsics):
    trajectory = np.loadtxt(source / "processed/trajectory/gt-tum.txt", ndmin=2)
    images = dest / "images"
    images.mkdir()
    poses = []
    with zipfile.ZipFile(source / "raw/images.zip") as archive:
        names = sorted(n for n in archive.namelist() if n.startswith("cam0/") and n.lower().endswith(".jpg"))
        for name in tqdm(names[:MAX_FRAMES], desc=source.name, unit="frame"):
            gaps = np.abs(trajectory[:, 0] - float(Path(name).stem))
            index = gaps.argmin()
            if gaps[index] > MAX_TIME_GAP:
                continue
            frame = cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            rectified = cv2.remap(frame, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            path = images / f"{len(poses):06d}.png"
            if not cv2.imwrite(str(path), rectified):
                raise OSError(f"Could not write {path}")
            world_from_base = np.eye(4)
            world_from_base[:3, :3] = Rotation.from_quat(trajectory[index, 4:8]).as_matrix()
            world_from_base[:3, 3] = trajectory[index, 1:4]
            poses.append((world_from_base @ base_from_camera).flatten())

    if not poses:
        raise ValueError(f"No cam0 frames matched the trajectory in {source}")
    np.savetxt(dest / "poses_c2w.txt", poses, fmt="%.10f")
    np.savetxt(dest / "intrinsics.txt", [intrinsics], fmt="%.10f %.10f %.10f %.10f %d %d")
    print(f"{source.name}: saved {len(poses)} of {min(len(names), MAX_FRAMES)} frames")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_dir", required=True, type=Path, help="Root with calibration/ and sequences/")
    parser.add_argument("--output_dir", required=True, type=Path, help="Processed root for --oxford")
    parser.add_argument("--sequence", choices=PROCESS_SCENE, help="Process only this dated sequence")
    args = parser.parse_args()
    root = args.dataset_dir / "sequences"
    names = [args.sequence] if args.sequence else [name for name in PROCESS_SCENE if (root / name).is_dir()]
    if not names:
        parser.error(f"No benchmark sequences found in {root}")
    params = calibration(args.dataset_dir / "calibration")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        dest = args.output_dir / name[11:]  # Strip YYYY-MM-DD-
        if dest.exists():
            print(f"Skipping existing {dest}")
            continue
        # Publish only complete sequences so interrupted runs can be restarted.
        with TemporaryDirectory(dir=args.output_dir) as tmp:
            process(root / name, Path(tmp), *params)
            Path(tmp).rename(dest)


if __name__ == "__main__":
    main()
