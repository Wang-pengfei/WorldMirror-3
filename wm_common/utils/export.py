"""Shared sequence exports. All poses are OpenCV camera-to-world unless noted."""

from contextlib import ExitStack
import json
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

DEFAULT_FORMATS = ("frames", "ply", "svg")
FORMATS = (*DEFAULT_FORMATS, "colmap", "npz", "glb", "depth_vis", "video")
CLOUD_FORMATS = {"ply", "colmap", "glb"}


def _sample_points(rgb, depth, conf, pose, K, stride, threshold, previous, tolerance):
    v, u = np.mgrid[0 : depth.shape[0] : stride, 0 : depth.shape[1] : stride]
    keep = depth[v, u] > 0
    if threshold is not None:
        keep &= conf[v, u] >= threshold
    v, u = v[keep], u[keep]
    rays = np.column_stack((u, v, np.ones_like(u))) @ np.linalg.inv(K).T
    xyz = (rays * depth[v, u, None]) @ pose[:3, :3].T + pose[:3, 3]
    colors = rgb[v, u]
    confidence = conf[v, u]
    if previous is not None:
        prev_depth, prev_pose, prev_K = previous
        cam = (xyz - prev_pose[:3, 3]) @ prev_pose[:3, :3]
        projected = cam @ prev_K.T
        z = projected[:, 2]
        x, y = (projected[:, :2] / np.maximum(z[:, None], 1e-8)).T
        h, w = prev_depth.shape
        visible = (z > 0) & (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
        ref = prev_depth[
            np.rint(y[visible]).astype(int), np.rint(x[visible]).astype(int)
        ]
        consistent = (ref > 0) & (np.abs(ref - z[visible]) <= tolerance * ref)
        xyz, colors = xyz[visible][consistent], colors[visible][consistent]
        confidence = confidence[visible][consistent]
    return xyz.astype(np.float32), colors, confidence


def require_glb():
    try:
        import trimesh
    except ModuleNotFoundError as exc:
        if exc.name != "trimesh":
            raise
        raise RuntimeError(
            'GLB export requires trimesh. Run python -m pip install -e ".[glb]" '
            'from the checkout or python -m pip install trimesh==4.7.1.'
        ) from exc
    return trimesh


def _write_glb(path, xyz, colors, keep):
    trimesh = require_glb()

    # OpenCV camera axes (right, down, forward) to glTF (right, up, back).
    points = xyz[keep] * np.array([1, -1, -1], dtype=np.float32)
    cloud = trimesh.points.PointCloud(points, colors[keep])
    cloud.export(str(path), file_type="glb")


def _write_colmap(root, files, poses, intrinsics, sizes, xyz, colors, image_names, image_loader):
    """Binary PINHOLE model with untracked 3DGS seeds, not SfM observations."""
    sparse = root / "sparse/0"
    sparse.mkdir(parents=True)
    images = root / "images"
    images.mkdir()
    with (
        (sparse / "cameras.bin").open("wb") as cameras,
        (sparse / "images.bin").open("wb") as views,
    ):
        cameras.write(struct.pack("<Q", len(files)))
        views.write(struct.pack("<Q", len(files)))
        for i, (file, pose, K, size) in enumerate(
            zip(files, poses, intrinsics, sizes), 1
        ):
            name = image_names[i - 1]
            if image_loader is None:
                shutil.copyfile(file, images / name)
                with Image.open(file) as original:
                    w, h = original.size
            else:
                # Use the same alpha handling and metadata removal as inference.
                original = image_loader(file)
                w, h = original.size
                original.save(images / name)
            sx, sy = np.array([w, h]) / size
            cameras.write(
                struct.pack(
                    "<iiQQ4d",
                    i,
                    1,
                    w,
                    h,
                    K[0, 0] * sx,
                    K[1, 1] * sy,
                    K[0, 2] * sx,
                    K[1, 2] * sy,
                )
            )
            w2c = np.linalg.inv(pose)
            q = Rotation.from_matrix(w2c[:3, :3]).as_quat()
            views.write(struct.pack("<i7di", i, *np.roll(q, 1), *w2c[:3, 3], i))
            views.write(
                name.encode("utf8") + bytes(9)
            )  # NUL + zero 2D observations
    points = np.zeros(
        len(xyz),
        dtype=[
            ("id", "<u8"),
            ("xyz", "<f8", 3),
            ("rgb", "u1", 3),
            ("error", "<f8"),
            ("track_length", "<u8"),
        ],
    )
    points["id"] = np.arange(1, len(xyz) + 1)
    points["xyz"], points["rgb"] = xyz, colors
    with (sparse / "points3D.bin").open("wb") as f:
        f.write(struct.pack("<Q", len(xyz)))
        points.tofile(f)


def _write_ply(path, xyz, colors):
    vertices = np.empty(len(xyz), dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
    vertices["xyz"], vertices["rgb"] = xyz, colors
    with path.open("wb") as f:
        f.write(
            (
                f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
            ).encode()
        )
        vertices.tofile(f)


def _write_cameras(root, cameras, svg):
    np.savez(root / "cameras.npz", **cameras)
    poses = cameras["c2w"]
    centers = poses[:, :3, 3]
    quats = Rotation.from_matrix(poses[:, :3, :3]).as_quat()
    tum = np.column_stack((cameras["timestamps"], centers, quats))
    np.savetxt(root / "trajectory.txt", tum, fmt="%.12g")
    if svg:
        xz = centers[:, [0, 2]]
        xy = (xz - xz.min(axis=0)) * (480 / max(np.ptp(xz, axis=0).max(), 1e-8)) + 16
        line = " ".join(f"{x:.3f},{512 - y:.3f}" for x, y in xy)
        (root / "visualization/trajectory.svg").write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">'
            '<rect width="512" height="512" fill="white"/>'
            f'<polyline points="{line}" fill="none" stroke="#1856aa" stroke-width="2"/>'
            f'<circle cx="{xy[0, 0]}" cy="{512 - xy[0, 1]}" r="4" fill="#1856aa"/></svg>\n'
        )


def _write_archive(root, scratch, cameras):
    # Zip one array at a time, without materializing all RGB or depth frames in RAM.
    for key, array in cameras.items():
        np.save(scratch / f"{key}.npy", array)
    with ZipFile(root / "predictions.npz", "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(scratch.glob("*.npy")):
            archive.write(path, path.name)


def depth_preview(depth):
    import cv2

    valid = depth > 0
    if not valid.any():
        return np.zeros((*depth.shape, 3), dtype=np.uint8)
    low, high = np.percentile(depth[valid], [2, 98])
    scaled = np.clip((depth - low) / max(high - low, 1e-8), 0, 1)
    preview = cv2.applyColorMap(
        ((1 - scaled) * 255).astype(np.uint8), cv2.COLORMAP_TURBO
    )
    preview[~valid] = 0
    return preview


def export_sequence(
    output,
    files,
    predictions,
    metadata,
    *,
    mode="kv",
    formats=DEFAULT_FORMATS,
    fps=1.0,
    stride=8,
    max_points=1_000_000,
    min_confidence=None,
    depth_tolerance=None,
    point_cloud=None,
    image_loader=None,
    timestamps=None,
):
    """Consume ordered (CHW RGB tensor, prediction dictionary) pairs exactly once."""
    files = [Path(f) for f in files]
    formats = set(formats)
    if not files or not formats or formats.difference(FORMATS):
        raise ValueError("Expected image files and supported export formats")
    if not np.isfinite(fps) or fps <= 0 or stride < 1 or max_points < 1:
        raise ValueError("fps, point stride and maximum points must be positive")
    if min_confidence is not None and not np.isfinite(min_confidence):
        raise ValueError("Expected a finite confidence threshold")
    if depth_tolerance is not None and (
        not np.isfinite(depth_tolerance) or depth_tolerance < 0
    ):
        raise ValueError("Expected a nonnegative relative depth tolerance")
    count = len(files)
    times = np.arange(count) / fps if timestamps is None else np.asarray(timestamps, dtype=np.float64)
    if times.shape != (count,) or not np.isfinite(times).all():
        raise ValueError("Expected a finite timestamp for each frame")
    if "video" in formats:
        import cv2
    root = Path(output)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {root}")
    root.mkdir(exist_ok=True, parents=True)
    vis = root / "visualization"
    if formats & {"svg", "glb", "video", "depth_vis"}:
        vis.mkdir()
    if "depth_vis" in formats:
        (vis / "depth").mkdir()
    if "frames" in formats:
        (root / "frames").mkdir()

    poses, intrinsics, sizes = [], [], []
    clouds = []
    glb_masks = []
    previous = None
    image_names = [f"image_{i:04d}.png" if image_loader is not None else file.name for i, file in enumerate(files)]
    if "colmap" in formats and (len(set(image_names)) != count or any(
        not name or Path(name).name != name or name in (".", "..") for name in image_names
    )):
        raise ValueError("COLMAP requires unique image basenames")
    with ExitStack() as stack:
        if "npz" in formats:
            scratch = Path(stack.enter_context(TemporaryDirectory(dir=root)))
        for i, (file, (image, pred)) in enumerate(zip(files, predictions, strict=True)):
            h, w = image.shape[1:]
            if sizes and sizes[-1] != (w, h):
                raise ValueError("Inconsistent frame size")
            pose, K = pred["camera_poses"], pred["camera_intrs"]
            depth = pred["depth"].reshape(h, w)
            conf = pred["depth_conf"].reshape(h, w)
            if not all(np.isfinite(a).all() for a in (pose, K, depth, conf)):
                raise ValueError(f"Non-finite prediction for {file}")
            poses.append(pose)
            intrinsics.append(K)
            sizes.append((w, h))
            rgb = image.permute(1, 2, 0).mul(255).round().byte().numpy()
            if "frames" in formats:
                np.savez(root / f"frames/{i:06d}.npz", image=rgb, depth=depth, conf=conf)
            if "npz" in formats:
                for key, value in (("image", rgb), ("depth", depth), ("conf", conf)):
                    path = scratch / f"{key}.npy"
                    with path.open("ab") as stream:
                        if i == 0:
                            np.lib.format.write_array_header_2_0(
                                stream,
                                {
                                    "descr": value.dtype.str,
                                    "fortran_order": False,
                                    "shape": (count, *value.shape),
                                },
                            )
                        stream.write(value.tobytes())
            if point_cloud is None and formats & CLOUD_FORMATS:
                xyz, colors, confidence = _sample_points(
                    rgb,
                    depth,
                    conf,
                    pose,
                    K,
                    stride,
                    min_confidence,
                    previous,
                    depth_tolerance,
                )
                if depth_tolerance is not None:
                    previous = (depth, pose, K)
                # Evenly distribute a fixed point budget across the sequence.
                limit = (i + 1) * max_points // count - i * max_points // count
                if len(xyz) > limit:
                    ids = np.linspace(0, len(xyz) - 1, limit, dtype=int)
                    xyz, colors, confidence = xyz[ids], colors[ids], confidence[ids]
                if len(xyz):
                    clouds.append((xyz, colors))
                    if "glb" in formats and min_confidence is None:
                        # Depth confidence varies across frames. Keep ties on flat maps.
                        glb_masks.append(confidence >= np.median(confidence))
            if formats & {"depth_vis", "video"}:
                preview = depth_preview(depth)
                if "depth_vis" in formats:
                    Image.fromarray(preview[:, :, ::-1]).save(
                        vis / f"depth/{i:06d}.png"
                    )
                if "video" in formats:
                    if i == 0:
                        video = cv2.VideoWriter(
                            str(vis / "reconstruction.mp4"),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            fps,
                            (2 * w, h),
                        )
                        stack.callback(video.release)
                        if not video.isOpened():
                            raise RuntimeError("OpenCV could not open the MP4 encoder")
                    video.write(np.hstack((rgb[:, :, ::-1], preview)))

        cameras = dict(
            c2w=np.stack(poses),
            intrinsics=np.stack(intrinsics),
            image_names=np.array(image_names),
            image_size=np.array(sizes),
            timestamps=times,
        )
        _write_cameras(root, cameras, "svg" in formats)
        if "npz" in formats:
            _write_archive(root, scratch, cameras)
        if formats & CLOUD_FORMATS:
            if point_cloud is None and not clouds:
                raise ValueError(
                    "No points survived filtering. Check depth and point thresholds."
                )
            if point_cloud is None:
                xyz, colors = (np.concatenate(parts) for parts in zip(*clouds))
            else:
                xyz, colors = point_cloud
            if "ply" in formats:
                _write_ply(root / "pointcloud.ply", xyz, colors)
            if "colmap" in formats:
                _write_colmap(
                    root / "colmap", files, poses, intrinsics, sizes, xyz, colors, image_names, image_loader
                )
            if "glb" in formats:
                keep = np.concatenate(glb_masks) if glb_masks else slice(None)
                _write_glb(vis / "reconstruction.glb", xyz, colors, keep)

    info = dict(
        metadata,
        schema_version=1,
        mode=mode,
        formats=sorted(formats),
        frame_count=count,
        fps=fps,
        point_stride=stride if point_cloud is None else None,
        max_points=max_points,
        min_confidence=min_confidence,
        depth_tolerance=depth_tolerance,
        pose_convention="OpenCV c2w",
        depth="camera Z, monocular scale",
        image_size_order="width,height",
    )
    if "glb" in formats:
        info["glb"] = {
            "axes": "glTF (x, -y, -z)",
            "confidence": "per_frame_median" if min_confidence is None and point_cloud is None else min_confidence,
        }
    (root / "metadata.json").write_text(json.dumps(info, indent=2) + "\n")
