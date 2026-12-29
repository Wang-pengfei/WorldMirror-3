"""ScanNet++ release cameras with sparse depth from the aligned scan vertices."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .driving import project
from .pack import image
from .sources import frame


def vertices(path):
    with path.open("rb") as f:
        header = []
        for _ in range(64):
            line = f.readline(256).strip()
            if line == b"end_header":
                break
            header.append(line)
        else:
            raise ValueError("Incomplete ScanNet++ PLY header")
        if (
            header[:2] != [b"ply", b"format binary_little_endian 1.0"]
            or header[3:9]
            != [
                b"property float x",
                b"property float y",
                b"property float z",
                b"property uchar red",
                b"property uchar green",
                b"property uchar blue",
            ]
            or not header[9].startswith(b"element face ")
        ):
            raise ValueError("Expected the released XYZ/RGB ScanNet++ mesh")
        count = int(header[2].split()[-1])
        points = np.fromfile(f, dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)], count=count)
        if len(points) != count:
            raise ValueError("Truncated mesh")
        return points["xyz"].copy()


def scanpp(root, limit, camera):
    folder = root / camera
    colmap = folder / "colmap"
    cameras = {}
    for line in (colmap / "cameras.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        idx, model, w, h, *params = line.split()
        if model not in ("OPENCV_FISHEYE", "OPENCV"):
            raise ValueError("Unsupported ScanNet++ calibration")
        fx, fy, x, y, *dist = map(float, params)
        k = np.array([[fx, 0, x], [0, fy, y], [0, 0, 1]])
        width, height = int(w), int(h)
        scale = min(1, 1035 / width)
        size = (round(width * scale), round(height * scale))
        out = np.diag([size[0] / width, size[1] / height, 1]) @ k
        cv = cv2.fisheye if model == "OPENCV_FISHEYE" else cv2
        maps = cv.initUndistortRectifyMap(k, np.array(dist), np.eye(3), out, size, cv2.CV_32FC1)
        cameras[idx] = ((int(h), int(w)), out, maps)
    rows = []
    with (colmap / "images.txt").open() as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            _, qw, qx, qy, qz, tx, ty, tz, idx, name = line.split()
            next(f)
            if "/" in name or ".." in name:
                raise ValueError("Invalid scan image name")
            pose = np.eye(4)
            pose[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix().T
            pose[:3, 3] = -pose[:3, :3] @ np.array([tx, ty, tz], float)
            rows.append((name, idx, pose))
    rows = sorted(rows, key=lambda r: r[0])[:limit]

    def frames():
        points = vertices(root / "scans/mesh_aligned_0.05.ply")
        video = cv2.VideoCapture(str(folder / "rgb.mkv")) if camera == "iphone" else None
        cursor = 0
        try:
            for name, idx, pose in rows:
                if video is None:
                    rgb = image(folder / "resized_images" / name)
                else:
                    target = int(name.split("_")[-1].split(".")[0])
                    if target < cursor:
                        raise ValueError("Non-monotonic iPhone frame IDs")
                    while cursor <= target:
                        if not video.grab():
                            raise ValueError(f"Missing iPhone frame {target}")
                        cursor += 1
                    ok, bgr = video.retrieve()
                    if not ok:
                        raise ValueError("Cannot decode iPhone video")
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                shape, k, maps = cameras[idx]
                if rgb.shape[:2] != shape:
                    raise ValueError("Camera calibration dimensions disagree")
                rgb = cv2.remap(rgb, *maps, cv2.INTER_LINEAR)
                yield frame(rgb, project(points, pose, k, rgb.shape[:2]), k, pose)
        finally:
            if video is not None:
                video.release()

    return frames(), len(rows)
