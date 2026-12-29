"""One undistorted COLMAP model, with optional preprojected sparse Z depths."""

import json
from pathlib import Path

import cv2
import numpy as np

from .pack import image


def colmap(root, limit):
    import pycolmap

    # One folder per scene. UrbanScene3D's numeric names index the sorted photo list.
    photos = root / "images"
    if not photos.is_dir():
        photos = root / "rgbs"
    mapping = root / "extracted_list.json"
    names = None
    if mapping.exists():
        names = sorted(
            n for n in json.loads(mapping.read_text()) if n.lower().endswith((".jpg", ".jpeg"))
        )
    model = pycolmap.Reconstruction(str(root / "sparse/0"))
    rows = []
    for view in sorted(model.images.values(), key=lambda x: x.name):
        stem = Path(view.name).stem
        name = names[int(stem)] if names is not None else view.name
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Image outside COLMAP scene")
        path = photos / name
        if path.is_file():
            rows.append((path, view))
            if len(rows) == limit:
                break

    def frames():
        for path, view in rows:
            cam = model.cameras[view.camera_id]
            if cam.model.name not in ("PINHOLE", "SIMPLE_PINHOLE"):
                raise ValueError("Undistort the COLMAP model before conversion")
            rgb = image(path)
            h, w = rgb.shape[:2]
            if (w, h) != (cam.width, cam.height):
                raise ValueError("RGB dimensions disagree with camera")
            out_w = min(w, 2048)
            out_h = round(h * out_w / w)
            k = cam.calibration_matrix()
            k[:2] *= np.array([[out_w / w], [out_h / h]])
            pose = np.eye(4)
            pose[:3] = view.cam_from_world.inverse().matrix()
            rgb = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)
            z = np.full((out_h, out_w), np.inf, np.float32)
            depth = root / "depth_sparse" / (Path(view.name).stem + ".npy")
            if depth.exists():
                full = np.load(depth, allow_pickle=False)
                if full.shape != (h, w):
                    raise ValueError("Inconsistent sparse depth size")
                v, u = np.nonzero(full > 0)
                values = full[v, u]
            else:
                obs = [p for p in view.points2D if p.has_point3D()]
                if not obs:
                    raise ValueError(f"No triangulated observations for {path}")
                u, v = np.array([p.xy for p in obs]).T
                xyz = np.array([model.points3D[p.point3D_id].xyz for p in obs])
                values = (xyz - pose[:3, 3]) @ pose[:3, 2]
            keep = (values > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            np.minimum.at(
                z, ((v[keep] * out_h / h).astype(int), (u[keep] * out_w / w).astype(int)), values[keep]
            )
            z[~np.isfinite(z)] = 0
            yield {"rgb": rgb, "depth_m": z, "K": k, "c2w": pose}

    return frames(), len(rows)
