"""Read the public, pre-split SpatialBench scenes. GT is never fed to the network."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image

from wm_common.utils import cropping


# (scene count, frame count, SHA-256 of the sorted official multi-view index).
# Validate against the metadata shipped with the data instead of redistributing it.
SPLITS = {
    "sparse": (129, 900, "69b63e177361decd7621c990235b99c0d788989d4f2ad5d772da057e5a1fac20"),
    "medium": (129, 8245, "27df79c9b57a8f7eb63213a7781d1927de30de0349d83beacf478aff40b70a30"),
    "dense": (109, 63216, "de21d3727171bf8a10ab193b8a01f288a8d38c2e753308d578fbbae0d4709be9"),
}
FAR = {
    "dtu": 3, "eth3d": 30, "droid": 1, "tum": 5, "nrgbd": 10, "7scenes": 10,
    "adt": 10, "rlbench": 3, "robotwin": 3, "robolab": 3, "tanks_and_temples": 30,
    "vkitti": 80, "waymo": 50, "hiroom": 10, "ropedia": 8, "omniworld": 50,
    "scannetpp": 10, "kitti_odometry": 80,
}
MESH_DATASETS = {"7scenes", "dtu", "hiroom", "nrgbd", "scannetpp"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg"}
CALIBRATION = {"intrinsic.npy", "K_rect.npy", "K_distorted.npy", "distortion_coeffs.npy"}


@dataclass(frozen=True)
class Scene:
    directory: Path
    density: str
    source: str
    scene_id: str
    path: str
    indices: tuple[int, ...]

    @property
    def key(self):
        return f"{self.source}/{self.density}/{self.scene_id}"

    @property
    def has_mesh(self):
        return self.density != "sparse" and self.source in MESH_DATASETS

    def mesh(self, root):
        parts = Path(self.path).parts
        candidates = sorted((root / "pointcloud" / self.source / parts[0]).rglob("*.ply"))
        if self.source == "hiroom" and len(parts) > 1:
            matches = [p for p in candidates if parts[1] in p.name]
            if matches:
                candidates = matches
        if not candidates:
            raise FileNotFoundError(f"{self.key}: missing GT mesh under pointcloud/{self.source}/{parts[0]}")
        return candidates[0]


def index_digest(scenes):
    rows = sorted((s.source, s.scene_id, s.path, s.indices) for s in scenes)
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def discover(root, density, dataset=None, scene_id=None, limit=None):
    """Use the packed scene metadata as the index; never resample frame_indices."""
    scenes = {}
    for source in ([dataset] if dataset else sorted(FAR)):
        base = root / density / source
        for folder, dirs, files in os.walk(base):
            if "meta.json" not in files:
                continue
            dirs.clear()
            directory = Path(folder)
            meta = json.loads((directory / "meta.json").read_text())
            relative = directory.relative_to(base).as_posix()
            if (meta["source_dataset"], meta["scene_path"], meta["tags"]["view_density"]) != (
                source, relative, density
            ):
                raise ValueError(f"Inconsistent SpatialBench metadata at {directory}")
            indices = tuple(meta["frame_indices"])
            if len(indices) < 2 or meta.get("n_frames", len(indices)) != len(indices):
                raise ValueError(f"Inconsistent frame count at {directory}")
            for name in meta["scene_ids"]:
                if scene_id is not None and name != scene_id:
                    continue
                entry = Scene(directory, density, source, name, relative, indices)
                if entry.key in scenes:
                    raise ValueError(f"Duplicate scene: {entry.key}")
                scenes[entry.key] = entry
    selected = [scenes[key] for key in sorted(scenes)][:limit]
    if not selected:
        raise ValueError(f"No matching scenes in {root / density}")
    if not (dataset or scene_id or limit) and index_digest(selected) != SPLITS[density][2]:
        n, frames, _ = SPLITS[density]
        raise ValueError(f"{density}: expected the official {n} scenes / {frames} frames; "
                         f"found {len(selected)} scenes with a different index. "
                         "Check the release or use --dataset/--scene/--max-scenes for a subset.")
    return selected


def inventory(scene):
    """Cheap preflight, also used by the loader to prevent dropped or shifted views."""
    meta = json.loads((scene.directory / "meta.json").read_text())
    count = len(scene.indices)

    def paths(folder, extensions, optional=False, excluded=()):
        path = scene.directory / folder
        items = sorted(p for p in path.iterdir() if p.suffix.lower() in extensions
                       and p.name not in excluded) if path.is_dir() else []
        if not items and optional:
            return None
        if len(items) != count:
            raise ValueError(f"{scene.key}: {folder} has {len(items)} files, expected {count}")
        return items

    if meta["depth_format"] == "none" and scene.source != "kitti_odometry":
        raise ValueError(f"{scene.key}: missing depth GT")
    files = {"images": paths("images", IMAGE_EXTS), "poses": paths("poses", {".npy"})}
    if meta["depth_format"] != "none":
        files["depths"] = paths("depths", IMAGE_EXTS | {".exr", ".npy", ".bin"})
    if meta.get("intrinsic_mode", "shared") == "shared":
        shared = scene.directory / "intrinsics" / "intrinsic.npy"
        if not shared.is_file():
            raise FileNotFoundError(shared)
        files["intrinsics"] = [shared] * count
    else:
        files["intrinsics"] = paths("intrinsics", {".npy"}, excluded=CALIBRATION)
    for name in ("depth_masks", "aliasing_masks", "sky_masks", "conf_masks"):
        if name == "aliasing_masks" and scene.source == "hiroom":
            continue
        masks = paths(name, IMAGE_EXTS, optional=True)
        if masks:
            files[name] = masks
    return meta, files


def _read(path, flags=cv2.IMREAD_UNCHANGED):
    image = cv2.imread(str(path), flags)
    if image is None:
        raise OSError(f"Could not decode {path}")
    return image


def decode_depth(path, meta):
    fmt = meta["depth_format"]
    if fmt == "npy_float32_meters":
        return np.load(path).astype(np.float32)
    if fmt == "exr_float32":
        os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
        return _read(path).astype(np.float32)
    if fmt.startswith("float32_binary"):
        dims = re.search(r"_(\d+)x(\d+)$", fmt)
        if not dims:
            raise ValueError(f"Invalid depth format: {fmt}")
        return np.fromfile(path, dtype=np.float32).reshape(*map(int, dims.groups()))
    raw = _read(path).astype(np.float32)
    if fmt in ("uint16_png_div1000", "uint16_png_div1000_rectified"):
        return raw / 1000
    if fmt == "uint16_png_div100":
        raw[raw >= 65500] = 0
        return raw / 100
    if fmt == "uint16_png_div_655.35":
        return raw / 655.35
    if fmt == "uint16_png_inverse_encoded":
        unit = raw / 65535
        unit[(unit < 0.0015) | (raw > 65500)] = 0
        return unit / (1000 - 999 * unit) / 0.004 * float(meta.get("metric_scale", 1.0))
    raise ValueError(f"Unsupported depth format: {fmt}")


def _masked_depth(source, meta, files, i, shape):
    if "depths" not in files:
        return np.zeros(shape, np.float32)
    depth = decode_depth(files["depths"][i], meta)
    if depth.shape != shape:
        raise ValueError(f"RGB and depth dimensions differ for {files['images'][i]}")
    depth[~np.isfinite(depth) | (depth > FAR[source])] = 0
    for name in ("depth_masks", "aliasing_masks", "sky_masks", "conf_masks"):
        if name not in files:
            continue
        mask = _read(files[name][i], cv2.IMREAD_UNCHANGED if name == "conf_masks" else cv2.IMREAD_GRAYSCALE)
        if mask.shape != shape:
            raise ValueError(f"Wrong {name} resolution at {files[name][i]}")
        if name == "conf_masks":
            score = mask.astype(np.float32) / (65535 if mask.dtype == np.uint16 else 255)
            depth[score < (0.5 if source == "ropedia" else 0.3)] = 0
        else:
            depth[mask > 0 if name == "sky_masks" else mask == 0] = 0
    if source == "ropedia":
        limit = np.nanpercentile(depth, 80)
        if limit > 0:
            depth[depth > limit] = 0
    return depth


def _resize(rgb, depth, k, resolution):
    # Deterministic principal-point crop + resize + center crop. The same K
    # transforms are used by the public multi-view dataset with aug_crop=0.
    h, w = depth.shape
    x, y = np.rint(k[:2, 2]).astype(int)
    dx, dy = min(x, w - x), min(y, h - y)
    if dx <= w / 5 or dy <= h / 5:
        raise ValueError("Invalid principal point")
    image, depth, k = cropping.crop_image_depthmap(
        Image.fromarray(rgb), depth, k, (x - dx, y - dy, x + dx, y + dy)
    )
    image, depth, k = cropping.rescale_image_depthmap(image, depth, k, np.array(resolution))
    target = cropping.camera_matrix_of_crop(k, image.size, resolution, offset_factor=0.5)
    box = cropping.bbox_from_intrinsics_in_out(k, target, resolution)
    return cropping.crop_image_depthmap(image, depth, k, box)


def load_scene(scene, width=512):
    meta, files = inventory(scene)
    with Image.open(files["images"][0]) as first:
        height = round(first.height / first.width * width / 16) * 16
    count = len(scene.indices)
    # Allocate once: Dense scenes can have 1,800 views.
    images = np.empty((count, height, width, 3), np.uint8)
    depths = np.empty((count, height, width), np.float32)
    intrinsics = np.empty((count, 3, 3), np.float32)
    poses = np.empty((count, 3, 4), np.float32)
    flips = {x["basename"]: x for x in meta.get("pyrep_flip", [])}
    maps = None
    for i, path in enumerate(files["images"]):
        rgb = cv2.cvtColor(_read(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        depth = _masked_depth(scene.source, meta, files, i, rgb.shape[:2])
        k = np.load(files["intrinsics"][i])[:3, :3].astype(np.float32)
        poses[i] = np.load(files["poses"][i])[:3, :4]
        if scene.source == "scannetpp" and meta.get("image_state") == "distorted_original":
            if maps is None:
                folder = scene.directory / "intrinsics"
                maps = cv2.initUndistortRectifyMap(
                    np.load(folder / "K_distorted.npy").astype(np.float32),
                    np.load(folder / "distortion_coeffs.npy").astype(np.float32),
                    None, k, (rgb.shape[1], rgb.shape[0]), cv2.CV_16SC2,
                )
            rgb = cv2.remap(rgb, *maps, cv2.INTER_LINEAR)
        flip = flips.get(path.stem, {})
        for axis, name in enumerate(("flip_ud", "flip_lr")):
            if flip.get(name):
                rgb, depth = np.flip(rgb, axis), np.flip(depth, axis)
                k[1 - axis, 2] = depth.shape[axis] - 1 - k[1 - axis, 2]
        images[i], depths[i], intrinsics[i] = _resize(rgb, depth, k, (width, height))
    if not (np.isfinite(poses).all() and np.isfinite(intrinsics).all()):
        raise ValueError(f"Non-finite calibration for {scene.key}")
    return dict(images=images, depth=depths, intrinsic=intrinsics, extrinsic=poses, tags=meta["tags"])
