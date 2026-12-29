"""Waymo Perception v2 front camera and motion-compensated top LiDAR, first return."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .driving import project
from .sources import frame


def top_points(ranges, poses, inclinations, laser):
    h, w = ranges.shape
    if inclinations.shape != (h,) or poses.shape != (h, w, 6):
        raise ValueError("Waymo range image and calibration disagree")
    y, x = np.nonzero(ranges > 0)
    az = (1 - 2 * (x + 0.5) / w) * np.pi - np.arctan2(laser[1, 0], laser[0, 0])
    inc = inclinations[::-1][y]
    flat = ranges[y, x] * np.cos(inc)
    xyz = np.column_stack([flat * np.cos(az), flat * np.sin(az), ranges[y, x] * np.sin(inc)])
    vehicle = xyz @ laser[:3, :3].T + laser[:3, 3]
    motion = poses[y, x]
    return Rotation.from_euler("xyz", motion[:, :3]).apply(vehicle) + motion[:, 3:]


def waymo(path, limit):
    from pyarrow import parquet

    def table(name):
        return parquet.ParquetFile(path.parent.parent / name / path.name)

    def calibration(name, key):
        return next(r for r in table(name).read().to_pylist() if r[key] == 1)

    camera = calibration("camera_calibration", "key.camera_name")
    lidar = calibration("lidar_calibration", "key.laser_name")
    lens = "[CameraCalibrationComponent]."
    k = np.eye(3)
    k[0, 0], k[1, 1], k[0, 2], k[1, 2] = [
        camera[lens + "intrinsic." + s] for s in ("f_u", "f_v", "c_u", "c_v")
    ]
    dist = np.array([camera[lens + "intrinsic." + s] for s in ("k1", "k2", "p1", "p2", "k3")])
    camera_to_vehicle = np.asarray(camera[lens + "extrinsic.transform"]).reshape(4, 4)
    camera_to_vehicle = camera_to_vehicle[:, [1, 2, 0, 3]] * [-1, -1, 1, 1]
    laser = np.asarray(lidar["[LiDARCalibrationComponent].extrinsic.transform"]).reshape(4, 4)
    inclinations = np.asarray(lidar["[LiDARCalibrationComponent].beam_inclination.values"])
    timestamp = "key.frame_timestamp_micros"
    count = table("lidar_pose").metadata.num_rows
    if limit:
        count = min(count, limit)

    def records(name, key, fields):
        columns = [timestamp, key, *fields]
        last = -1
        for batch in table(name).iter_batches(10, columns=columns):
            for i, sensor in enumerate(batch.column(key).to_pylist()):
                if sensor != 1:
                    continue
                t = batch.column(timestamp)[i].as_py()
                if t <= last:
                    raise ValueError("Unordered Waymo segment")
                last = t
                yield t, [batch.column(s)[i] for s in fields]

    def scans(name, prefix):
        fields = [f"[{prefix}Component].range_image_return1.{k}" for k in ("values", "shape")]
        for t, (values, shape) in records(name, "key.laser_name", fields):
            yield t, values.values.to_numpy().reshape(shape.as_py())

    def frames():
        images = records(
            "camera_image",
            "key.camera_name",
            ["[CameraImageComponent].image", "[CameraImageComponent].pose.transform"],
        )
        ranges = scans("lidar", "LiDAR")
        poses = scans("lidar_pose", "LiDARPose")
        for _ in range(count):
            t, (data, transform) = next(images)
            t1, r = next(ranges)
            t2, p = next(poses)
            if not t == t1 == t2:
                raise ValueError("Unmatched Waymo timestamps")
            bgr = cv2.imdecode(np.frombuffer(data.as_py(), np.uint8), cv2.IMREAD_COLOR)
            h, w = bgr.shape[:2]
            out = np.diag([768 / w, 512 / h, 1]) @ k
            maps = cv2.initUndistortRectifyMap(k, dist, None, out, (768, 512), cv2.CV_32FC1)
            rgb = cv2.cvtColor(cv2.remap(bgr, *maps, cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
            cam = np.asarray(transform.as_py()).reshape(4, 4) @ camera_to_vehicle
            points = top_points(r[:, :, 0], p, inclinations, laser)
            yield frame(rgb, project(points, cam, out, rgb.shape[:2]), out, cam)

    return frames(), count
