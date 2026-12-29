"""Stream aligned per-frame RGB-D NPZ files into one native-resolution H5 trajectory."""

import os
from tempfile import NamedTemporaryFile

import cv2
import h5py
import numpy as np

from .schema import (
    CONVENTIONS,
    DIRECTIONS,
    RELATIVE,
    FLOAT_NORMAL_VERSION,
    VERSION,
    check_frame,
    check_stream,
)


def write_stream(group, frames, count, *, camera=False, relative=False, normal_factory=None):
    """Adapters yield rgb, depth_m, K, c2w and optional normal arrays, in row order."""
    if count < 1:
        raise ValueError("Empty RGB-D stream")
    any_valid = False
    for i, frame in enumerate(frames):
        rgb = frame["rgb"]
        z = np.asarray(frame["depth_m"], np.float32)
        mask = frame.get("valid_mask")
        if mask is not None:
            if mask.dtype != np.bool_ or mask.shape != z.shape:
                raise ValueError("Expected a boolean depth mask")
            z = np.where(mask, z, 0)
        k = np.asarray(frame["K"], np.float32)
        pose = np.asarray(frame["c2w"], np.float32)
        normal = frame.get("normal")
        encoded_normal = "normal_u8" in frame
        if encoded_normal:
            if normal is not None or frame["normal_u8"].dtype != np.uint8:
                raise ValueError("Expected only encoded uint8 normals")
            normal = frame["normal_u8"]
        if normal is not None and not encoded_normal:
            if normal.dtype.kind != "f":
                raise ValueError("Provide float camera normals")
            normal = normal.astype(np.float32)
        check_frame(rgb, z, k, pose, normal)
        any_valid |= bool((z > 0).any())
        if i == 0:
            h, w = z.shape
            provided = normal is not None
            encoded_input = encoded_normal
            # ScanNet is a single stream. Keep floating input at training
            # precision and use the existing v1 layout for encoded bytes.
            floating = group.file.attrs.get("source") == "scannet" and provided and not encoded_input
            if floating:
                group.file.attrs["rgbd_schema"] = FLOAT_NORMAL_VERSION
            group.attrs.update(
                **(RELATIVE if relative else CONVENTIONS),
                num_frames=count,
                height=h,
                width=w,
                normal_source="provided" if provided else "depth2normal",
            )
            group.create_dataset("rgb", (count,), dtype=h5py.vlen_dtype(np.uint8))
            for name, shape in (("depth", (h, w)), ("normal", (h, w, 3))):
                group.create_dataset(
                    name,
                    (count, *shape),
                    dtype="u1" if name == "normal" and not floating else "f4",
                    chunks=(1, *shape),
                    compression="lzf",
                )
            group.create_dataset("intrinsics", (count, 3, 3), dtype="f4")
            group.create_dataset("poses", (count, 4, 4), dtype="f4")
            if camera:
                group.create_dataset("frame_idx", (count,), dtype="i8")
            if not provided:
                import torch

                if normal_factory is None:
                    raise ValueError("Missing normals: supply a normal_factory")
                d2n = normal_factory()
        if (i >= count or z.shape != (h, w) or provided != (normal is not None)
                or encoded_normal != encoded_input):
            raise ValueError("Inconsistent frame count, resolution or normal source")
        if not provided:
            depth = torch.from_numpy(np.ascontiguousarray(z))[None, None]
            with torch.no_grad():
                normals, _ = d2n(
                    depth, torch.from_numpy(np.ascontiguousarray(k))[None], depth > 0, scale=1.0
                )
            normal = normals[0].permute(1, 2, 0).numpy()
            normal[z <= 0] = 0
            check_frame(rgb, z, k, pose, normal)
        ok, encoded = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if not ok:
            raise ValueError("RGB encoding failed")
        group["rgb"][i] = encoded
        group["depth"][i] = z
        if not (encoded_input or floating):
            normal = np.rint((normal.clip(-1, 1) + 1) * 127.5).astype(np.uint8)
        group["normal"][i] = normal
        group["intrinsics"][i] = k
        group["poses"][i] = pose
        if camera:
            group["frame_idx"][i] = frame.get("frame_idx", i)
    if not any_valid or i + 1 != count:
        raise ValueError("Incomplete stream or no positive depth")
    check_stream(group, camera)


def publish(source, output, streams, *, sparse=False, relative=False, enhanced=False, normal_factory=None):
    if output.suffix != ".h5" or output.exists():
        raise ValueError("Use an unused .h5 output path")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Publish only closed, validated files. Hard linking also rejects concurrent writes.
    with NamedTemporaryFile(dir=output.parent, suffix=".partial") as tmp:
        with h5py.File(tmp.name, "w") as file:
            file.attrs.update(rgbd_schema=VERSION, source=source)
            if source == "tartanground":
                file.attrs["num_directions"] = len(DIRECTIONS)
            for camera, (frames, count) in streams.items():
                group = file.create_group(camera) if camera else file
                if sparse:
                    group.attrs["depth_source"] = "velodyne"
                if enhanced:
                    group.attrs["enhanced_normal"] = True
                write_stream(group, frames, count, camera=camera is not None, relative=relative,
                             normal_factory=normal_factory)
        os.link(tmp.name, output)
