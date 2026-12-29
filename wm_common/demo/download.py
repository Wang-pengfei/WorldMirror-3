"""Export the completed web scene using the CLI camera and point formats."""
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from wm_common.utils.export import _write_cameras, _write_ply
from .filters import EDGE, SKY
from .scene import POINTS
from wm_common.results import Reconstruction

MAX_VISIBILITY_VIEWS = 400


def scene_archive(folder: Path, confidence: int, sky=True, edges=True, model="delta3r") -> bytes:
    meta = json.loads((folder / "scene.json").read_text())
    count = meta["offsets"][-1]
    raw = (folder / "scene.bin").read_bytes()
    xyz = np.frombuffer(raw, "<f4", 3*count).reshape(-1, 3)
    rgb = np.frombuffer(raw, "u1", 3*count, 12*count).reshape(-1, 3)
    ranks = np.frombuffer(raw, "u1", count, 15*count)
    keep = ranks >= confidence * 2.55
    if meta.get("pointFlags"):
        flags = np.frombuffer(raw, "u1", count, 16*count)
        excluded = (SKY if sky else 0) | (EDGE if edges else 0)
        keep &= (flags & excluded) == 0
    times = np.asarray(meta["times"])
    cameras = dict(c2w=np.asarray(meta["poses"]), intrinsics=np.asarray(meta["K"]),
                   image_size=np.tile(meta["wh"], (len(times), 1)), timestamps=times,
                   image_names=np.array([f"{i:06d}" for i in range(len(times))]))
    archive = BytesIO()
    with TemporaryDirectory() as tmp, ZipFile(archive, "w") as out:
        root = Path(tmp)
        _write_ply(root / "pointcloud.ply", xyz[keep], rgb[keep])
        _write_cameras(root, cameras, svg=False)
        out.writestr("metadata.json", json.dumps({
            "schema_version": 1, "model": model, "formats": ["ply"],
            "frame_count": len(times), "pose_convention": "OpenCV c2w",
            "image_size_order": "width,height",
        }))
        for name in ("pointcloud.ply", "trajectory.txt", "cameras.npz"):
            out.write(root / name, name)
    return archive.getvalue()


def _artifacts(output):
    """Never include unrelated files, links, checkpoints or old archives."""
    trajectory = output / "visualization" / "trajectory.svg"
    if trajectory.is_file() and trajectory.resolve() == trajectory:
        yield trajectory
    for name in ("pointcloud.ply", "cameras.npz", "metadata.json", "trajectory.txt",
                 "points.ply", "camera_params.json", "run.json", "frame_metadata.json",
                 "preview.png", "alignment.json"):
        path = output / name
        if path.is_file() and not path.is_symlink():
            yield path
    for subdir, patterns in (("frames", ("{}.npz",)),
                             ("images", ("image_{}.jpg",)),
                             ("depth", ("depth_{}.npy", "depth_{}.png", "confidence_{}.png"))):
        folder = output / subdir
        if not folder.is_dir() or folder.is_symlink():
            continue
        for pattern in patterns:
            for path in sorted(folder.glob(pattern.format("[0-9]" * (6 if subdir == "frames" else 4)))):
                if path.is_file() and not path.is_symlink():
                    yield path


def full_archive(output, target, *, ply=None, filters=None):
    """Build on disk, substituting the selected PLY without mutating shared files."""
    if target.is_file():
        return target
    with TemporaryDirectory(dir=target.parent) as tmp:
        path = Path(tmp) / "results.zip"
        with ZipFile(path, "w") as archive:
            for file in _artifacts(output):
                if ply is not None and file.name == "pointcloud.ply":
                    archive.write(ply, file.name)
                elif filters is not None and file.name in ("metadata.json", "run.json"):
                    info = json.loads(file.read_text())
                    info["point_filters"] = filters
                    info["points"] = filters["points"]
                    archive.writestr(file.name, json.dumps(info, indent=2))
                else:
                    archive.write(file, file.relative_to(output))
        path.replace(target)
    return target


def cloud_sample(folder):
    """Read the same arrays as the WebGL renderer, in the same order."""
    meta = json.loads((folder / "scene.json").read_text())
    n = meta["offsets"][-1]
    raw = np.memmap(folder / "scene.bin", dtype="u1", mode="r")
    if len(raw) != 17 * n:
        raise ValueError("Incomplete point cloud")
    xyz = raw[:12*n].view("<f4").reshape(n, 3)
    return meta, xyz, raw[12*n:15*n].reshape(n, 3), raw[15*n:16*n], raw[16*n:]


def save_cloud(folder, output):
    """Persist the unfiltered base cloud alongside the original per-frame results."""
    _, xyz, rgb, _, _ = cloud_sample(folder)
    _write_ply(output / "pointcloud.ply", xyz, rgb)
    for name in ("metadata.json", "run.json"):
        file = output / name
        if not file.exists():
            continue
        info = json.loads(file.read_text())
        info.update(points=len(xyz), max_points=POINTS, point_stride=None)
        config = info.get("config", info)
        key = "export_format" if name == "run.json" else "formats"
        config[key] = sorted(set(config[key]) | {"ply"})
        if name == "run.json":
            info["points_before_visibility"] = len(xyz)
        file.write_text(json.dumps(info, indent=2))


def deferred_sky(job, segment):
    """Only run on the serial inference worker. Keep cached example files immutable."""
    meta, xyz, *_ = cloud_sample(job.result)
    path = job.root / "sky.bin"
    if not path.exists():
        scene = Reconstruction(job.output)
        pixels = np.memmap(job.result / "pixels.bin", dtype="<u4", mode="r")
        masks = np.empty(len(xyz), "u1")
        for i, (a, b) in enumerate(zip(meta["offsets"], meta["offsets"][1:])):
            frame = scene.frame(i)
            sky = segment(frame["image"], frame["depth"])
            masks[a:b] = sky.ravel()[pixels[a:b]]
        tmp = path.with_suffix(".tmp")
        masks.tofile(tmp)
        tmp.replace(path)
    return path.read_bytes()


def deferred_visibility(job, device):
    """Compute a geometry-only exclusion mask once, independent of display filters."""
    from wm_common.utils.visibility import filter_points_by_visibility

    path = job.root / "visibility.bin"
    if path.exists():
        return path.read_bytes()
    _, xyz, rgb, _, _ = cloud_sample(job.result)
    scene = Reconstruction(job.output)
    # Two reference groups sample every other view. Three references need five frames.
    if len(scene) < 5:
        path.write_bytes(bytes(len(xyz)))
        return path.read_bytes()
    indices = np.linspace(0, len(scene)-1, min(MAX_VISIBILITY_VIEWS, len(scene)), dtype=int)
    w, h = scene.image_size[0]
    depth = np.empty((len(indices), h, w), dtype=np.float32)
    images = np.empty((*depth.shape, 3), dtype=np.uint8)
    for j, i in enumerate(indices):
        frame = scene.frame(i)
        depth[j], images[j] = frame["depth"], frame["image"]
    raw = dict(depth=depth, rgb=images, c2w=scene.c2w[indices], K=scene.intrinsics[indices])
    keep, _ = filter_points_by_visibility(xyz, rgb, raw, depth > 0, device=device)
    tmp = path.with_suffix(".tmp")
    (~keep).astype("u1").tofile(tmp)
    tmp.replace(path)
    return path.read_bytes()


def filtered_ply(job, path, confidence, sky, edge_steps, visibility):
    meta, xyz, rgb, ranks, flags = cloud_sample(job.result)
    keep = ranks >= confidence * 2.55
    if sky:
        if meta["skyReady"]:
            keep &= (flags & SKY) == 0
        else:
            keep &= np.fromfile(job.root / "sky.bin", "u1") == 0
    if edge_steps:
        keep &= (flags >> 2) <= edge_steps
    if visibility:
        keep &= np.fromfile(job.root / "visibility.bin", "u1") == 0
    _write_ply(path, xyz[keep], rgb[keep])
    return dict(confidence_percent=confidence, sky=sky, edge_threshold=edge_steps / 200,
                visibility=visibility, points=int(keep.sum()))
