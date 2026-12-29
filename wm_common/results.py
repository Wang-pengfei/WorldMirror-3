"""Read either pipeline's reconstruction without loading a model."""
import json
from pathlib import Path

import numpy as np


class Reconstruction:
    """Camera arrays and lazy frame access. Frame indices are zero-based."""

    def __init__(self, folder):
        self.root = Path(folder).resolve()
        self.legacy = not (self.root / "cameras.npz").exists() and (self.root / "camera_params.json").exists()
        self.camera_path = self.root / ("camera_params.json" if self.legacy else "cameras.npz")
        self.cloud_path = self.root / ("points.ply" if self.legacy else "pointcloud.ply")
        if self.legacy:
            data = json.loads(self._file(self.camera_path).read_text())
            self.c2w = np.asarray([m["matrix"] for m in data["extrinsics"]], dtype=np.float32)
            self.intrinsics = np.asarray([m["matrix"] for m in data["intrinsics"]], dtype=np.float32)
            self.image_names = np.array([f"image_{i:04d}.jpg" for i in range(len(self.c2w))])
            self.metadata = {"model": "worldmirror3", "schema_version": 0}
            self.timestamps = self.image_size = None
        else:
            self.metadata = json.loads(self._file(self.root / "metadata.json").read_text())
            with np.load(self._file(self.camera_path), allow_pickle=False) as cameras:
                self.c2w = cameras["c2w"]
                self.intrinsics = cameras["intrinsics"]
                self.image_names = cameras["image_names"]
                self.image_size = cameras["image_size"]
                self.timestamps = cameras["timestamps"]
        if not len(self) or len(self.c2w) != len(self) or len(self.intrinsics) != len(self):
            raise ValueError("Inconsistent camera and frame counts")

    @staticmethod
    def _file(path):
        if not path.is_file() or path.resolve() != path:
            raise FileNotFoundError(f"Missing or linked reconstruction file: {path.name}")
        return path

    def __len__(self):
        return len(self.image_names)

    def frame(self, index):
        if not 0 <= index < len(self):
            raise IndexError("Frame index out of range")
        if self.legacy:
            from PIL import Image
            depth = self._file(self.root / "depth" / f"depth_{index:04d}.npy")
            result = {"depth": np.load(depth, allow_pickle=False)}
            image = self.root / "images" / f"image_{index:04d}.jpg"
            if image.is_file():
                with Image.open(self._file(image)) as rgb:
                    result["image"] = np.asarray(rgb.convert("RGB"))
            return result
        if "frames" not in self.metadata["formats"]:
            raise ValueError("Request --export-format frames ply to inspect individual frames")
        with np.load(self._file(self.root / "frames" / f"{index:06d}.npz"), allow_pickle=False) as frame:
            return dict(frame)
