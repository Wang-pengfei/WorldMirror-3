"""Official OmniWorld annotations, without deserializing object arrays."""

import json
import pickletools

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from .convert import u16
from .sources import frame, game_depth


def game(root, limit, split):
    split = split or "0"
    if not split.isdecimal():
        raise ValueError("Select a numeric OmniWorld-Game split")
    ids = json.loads((root / "split_info.json").read_text())["split"][int(split)]
    cam = json.loads((root / "camera" / f"split_{split}.json").read_text())
    rows = list(zip(ids, cam["focals"], cam["quats"], cam["trans"], strict=True))[:limit]

    def frames():
        for idx, focal, q, t in rows:
            name = f"{idx:06d}.png"
            k = np.array([[focal, 0, cam["cx"]], [0, focal, cam["cy"]], [0, 0, 1]])
            w2c = np.eye(4)
            w2c[:3, :3] = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
            w2c[:3, 3] = t
            yield frame(root / "color" / name, game_depth(root / "depth" / name), k, np.linalg.inv(w2c))

    return frames(), len(rows)


def camera_info(path, serial):
    # The release NPY wraps small float64 matrices in an object dictionary.
    # Inspect literal data, never execute the pickle.
    with path.open("rb") as f:
        if np.lib.format.read_magic(f) != (1, 0):
            raise ValueError("Expected NPY v1 camera metadata")
        shape, _, dtype = np.lib.format.read_array_header_1_0(f)
        if shape != () or not dtype.hasobject or path.stat().st_size > 1024**2:
            raise ValueError("Unexpected camera metadata")
        current = matrix = count = None
        # Later cameras can refer to the first frame_count key by its memo index.
        memo = {}
        key = None
        for op, value, _ in pickletools.genops(f):
            if op.name in ("BINPUT", "LONG_BINPUT", "MEMOIZE"):
                memo[len(memo) if value is None else value] = key
                continue
            if op.name in ("BINGET", "LONG_BINGET"):
                value = memo.get(value)
            if isinstance(value, str) and value.isdecimal():
                current = value
                matrix = count = None
            if current == serial:
                if isinstance(value, bytes) and len(value) == 72:
                    matrix = np.frombuffer(value, dtype="<f8").reshape(3, 3)
                if key == "frame_count" and op.name in ("BININT", "BININT1", "BININT2"):
                    count = value
                if matrix is not None and count is not None:
                    return matrix, count
            key = value if isinstance(value, str) else None
    raise ValueError("No matching DROID camera calibration")


def droid(root, limit, serial):
    if not serial or not serial.isdecimal():
        raise ValueError("Select a DROID camera serial with --camera")
    k, camera_count = camera_info(root / "camera_info_dict.npy", serial)
    depth_dir = root / "foundation_stereo" / serial
    path = root / "recordings/MP4" / f"{serial}.mp4"
    video = cv2.VideoCapture(str(path))
    try:
        video_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        video.release()
    with h5py.File(root / "trajectory.h5") as f:
        trajectory = f[f"observation/camera_extrinsics/{serial}_left"]
        lengths = {
            "video": video_count,
            "depth": sum(1 for _ in depth_dir.glob("*.png")),
            "trajectory": len(trajectory),
            "camera": camera_count,
        }
        low, high = min(lengths.values()), max(lengths.values())
        # Allow small end-of-stream differences, including a terminal robot state.
        if low <= 0 or high - low > max(5, 0.05 * high):
            raise ValueError(f"Misaligned DROID streams for {serial}: {lengths}")
        count = min(low, limit or low)
        poses = trajectory[:count]

    def frames():
        video = cv2.VideoCapture(str(path))
        try:
            for i, extr in enumerate(poses):
                ok, bgr = video.read()
                if not ok:
                    raise ValueError(f"Missing DROID video frame {i}")
                z = u16(depth_dir / f"{i}.png").astype(np.float32) * (10 / 65535)
                if z.shape != bgr.shape[:2]:
                    z = cv2.resize(z, bgr.shape[1::-1], interpolation=cv2.INTER_NEAREST)
                z[(z < 0.05) | (z > 5)] = 0
                pose = np.eye(4)
                pose[:3, :3] = Rotation.from_euler("xyz", extr[3:]).as_matrix()
                pose[:3, 3] = extr[:3]
                yield frame(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), z, k, pose)
        finally:
            video.release()

    return frames(), count
