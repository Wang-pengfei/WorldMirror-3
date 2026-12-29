"""Native-resolution OpenCV RGB-D streams. No sampling or augmentation here."""

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

from ..registry import REGISTRY, canonical

VERSION = "delta3r-rgbd-v1"
FLOAT_NORMAL_VERSION = "delta3r-rgbd-v2"
DIRECTIONS = ("front", "back", "left", "right", "top", "bottom")
CONVENTIONS = {"depth_type": "z_m", "pose_type": "opencv_c2w_m", "normal_space": "opencv_camera"}


RELATIVE = dict(CONVENTIONS, depth_type="z_scene", pose_type="opencv_c2w_scene")


LEGACY_DIRECT = frozenset(("ase", "kitti360", "midair", "tartanair", "tartanair_v2", "tartanground"))


# Match the historical single-stream converter without rewriting the episode.
DEFAULT_CAMERA = {"behavior1k": "cam2", "kitscenes": "cam0", "rawmantic": "cam0"}


CAMERA_ROWS = frozenset(("a2d2", "card", "ddad", "dsec", "pandaset", "waymo_v2"))
FACE_ROWS = frozenset(("holo360d", "panocarla"))
FILTERED_ROWS = CAMERA_ROWS | FACE_ROWS | {"scannetpp_dslr_iphone"}


def check_legacy_name(file, source):
    label = REGISTRY[source].label
    actual = file.attrs.get("dataset_name", "").lower()
    names = {source, (label or source).lower()}
    if source == "co3d":
        names.add("co3d_v2")
    if source.startswith("scannetpp"):
        names.add("scannet++")
    if not label or actual not in names:
        raise ValueError(f"Unexpected legacy dataset {actual!r} for {source}")


def select(file, source, camera):
    """Match the converter's camera defaults when indexing existing H5 files."""
    if source in DEFAULT_CAMERA:
        key = camera or DEFAULT_CAMERA[source]
        if not key.startswith("cam") or not key[3:].isdecimal() or key not in file:
            raise ValueError(f"Unknown camera {key}")
        return file[key], None
    if source in FACE_ROWS:
        group, _, face = (camera or "cube:0").partition(":")
        name = next((k for k in file if k.split("_")[0] == group), None)
        if name is None or not face.isdecimal():
            raise ValueError("Expected cube:N or face21:N")
        g = file[name]
        return g, np.flatnonzero(g["face_idx"][:] == int(face))
    if source in CAMERA_ROWS:
        return file, np.flatnonzero(file["cam_idx"][:] == int(camera or "0"))
    if source.startswith("scannetpp") and "hw" in file:
        names = file["frame_names"].asstr()[:]
        dslr = np.array(["DSC" in n for n in names])
        if camera not in (None, "dslr", "iphone"):
            raise ValueError("Expected dslr or iphone")
        return file, np.flatnonzero(~dslr if camera == "iphone" else dslr)
    if camera is not None and not (source == "adt" and camera in ("real", "synthetic")):
        raise ValueError(f"Unexpected camera {camera}")
    return file, None


def rgb_field(group, *, training=False):
    if training and group.attrs.get("dataset_name", "").lower() == "adt" and "rgb_synthetic" in group:
        return "rgb_synthetic"
    if group.attrs.get("dataset_name", "").lower() == "adt" and "rgb" not in group:
        return "rgb_real"
    return "rgb"


def identify(file, source):
    """Identify storage independently of eligibility for temporal sampling."""
    source = canonical(source)
    version = file.attrs.get("rgbd_schema")
    if version is not None:
        if version not in (VERSION, FLOAT_NORMAL_VERSION):
            raise ValueError(f"Unsupported RGB-D schema {version!r}")
        if file.attrs.get("source") != source:
            raise ValueError(f"Source mismatch for {source} in {file.filename}")
        return version
    # Older files are often untagged. Require an explicit source for those
    # and reject contradictory metadata for the directly supported layouts.
    name = file.attrs.get("dataset_name", "").lower()
    if source in ("ase", "midair", "scannet", "megadepth", "eden") and name and name != source:
        raise ValueError(f"Source mismatch for {source} in {file.filename}")
    if source in FACE_ROWS:
        return "legacy-faces"
    if source in DEFAULT_CAMERA or (source == "kitti360" and any(k.startswith("cam") for k in file)):
        return "legacy-cameras"
    if "hw" in file or "depth_shape" in file:
        return "legacy-variable"
    return "legacy-dense"


def check_source(file, source):
    """Validate a source for the legacy fixed-width temporal plan."""
    layout = identify(file, source)
    if layout in (VERSION, FLOAT_NORMAL_VERSION):
        return
    if source in DEFAULT_CAMERA:
        key = DEFAULT_CAMERA[source]
        available = key in file if source == "rawmantic" else any(
            k.startswith("cam") and k[3:].isdigit() for k in file
        )
        if file.attrs.get("dataset_name", "").lower() != source or not available:
            raise ValueError(f"Expected {source} camera group in {file.filename}")
        return
    if source == "co3d":
        if file.attrs.get("dataset_name", "").lower() != "co3d_v2" or "hw" not in file:
            raise ValueError("Expected variable-resolution Co3D_v2")
        return
    if source == "scannet":
        check_legacy_name(file, source)
        if layout != "legacy-dense" or file.attrs.get("format_version") != 1:
            raise ValueError("Unsupported legacy ScanNet format")
        if file.attrs.get("normal_source") not in ("moge", "depth2normal"):
            raise ValueError("Unknown legacy ScanNet normal source")
        return
    if source not in LEGACY_DIRECT:
        check_legacy_name(file, source)
        if source == "scannetpp_dslr_iphone" and "hw" not in file:
            raise ValueError("Expected mixed ScanNet++ frame table")
        if source == "scannetpp_dslr" and "hw" in file:
            raise ValueError("Expected DSLR-only ScanNet++ scene")


def fields(group):
    """Resolve depth and normals independently for native and legacy layouts."""
    depth = next((k for k in ("infinidepth_depth", "depth_clean", "depth_flat") if k in group), "depth")
    normal = next((k for k in ("moge_normal", "normalmap") if k in group), "normal")
    return depth, normal


def check_stream(group, camera=False):
    version = group.file.attrs.get("rgbd_schema")
    if version is not None:
        conventions = RELATIVE if group.attrs.get("depth_type") == "z_scene" else CONVENTIONS
        if version not in (VERSION, FLOAT_NORMAL_VERSION) or any(group.attrs.get(k) != v for k, v in conventions.items()):
            raise ValueError("Unsupported RGB-D schema or geometry convention")
        if group.attrs.get("normal_source") not in ("provided", "depth2normal"):
            raise ValueError("Missing or invalid normal_source")
    depth, normal = fields(group)
    if version and (depth, normal, rgb_field(group)) != ("depth", "normal", "rgb"):
        raise ValueError("Native streams require depth and normal")
    names = [rgb_field(group), depth, normal, "intrinsics", "poses"]
    if camera:
        names.append("frame_idx")
    missing = [k for k in names if k not in group]
    if missing:
        raise ValueError(f"Missing fields in {group.name}: {missing}")
    z = group[depth]
    variable = not version and ("hw" in group or depth == "depth_flat")
    if variable:
        n = len(z)
        hw = group["hw" if "hw" in group else "depth_shape"]
        if (not n or hw.shape != (n, 2) or hw.dtype.kind not in "iu"
                or z.shape != (n,) or h5py.check_vlen_dtype(z.dtype) not in (np.dtype("f2"), np.dtype("f4"))
                or group[normal].shape != (n,)
                or h5py.check_vlen_dtype(group[normal].dtype) not in (np.dtype("u1"), np.dtype("f2"), np.dtype("f4"))):
            raise ValueError("Invalid variable RGB-D layout")
        h = w = None
    else:
        if z.ndim != 3 or min(z.shape) < 1 or z.dtype.kind != "f":
            raise ValueError("Depth must be floating point [N,H,W]")
        n, h, w = z.shape
        normals = group[normal]
        if not version and group.attrs.get("dataset_name", "").lower() == "xperience":
            h, w = int(group.attrs["height"]), int(group.attrs["width"])
            if "confidence" in group and group["confidence"].shape != z.shape:
                raise ValueError("Misaligned Xperience confidence")
        if normals.shape != (n, h, w, 3) or not (normals.dtype.kind == "f" or normals.dtype == np.uint8):
            raise ValueError("Invalid normal layout")
    expected = np.float32 if version == FLOAT_NORMAL_VERSION else np.uint8
    if version and (z.dtype != np.float32 or group[normal].dtype != expected):
        raise ValueError(f"Expected float32 depth and {np.dtype(expected)} normals")
    attrs = group.attrs
    for k, size in (("height", h), ("width", w), ("num_frames", n)):
        if size is not None and (version or (camera and k != "num_frames") or k in attrs) and attrs.get(k) != size:
            raise ValueError(f"Incorrect {k}, expected {size}")
    rgb = group[rgb_field(group)]
    if rgb.shape != (n,) or h5py.check_vlen_dtype(rgb.dtype) != np.dtype("uint8"):
        raise ValueError("Expected variable-length uint8 encoded RGB")
    # Some legacy cameras store exact pixel coordinates as integers.
    numeric = "f" if version else "fiu"
    for k, dim in (("intrinsics", 3), ("poses", 4)):
        if (
            group[k].shape != (n, dim, dim)
            or group[k].dtype.kind not in numeric
            or (version and group[k].dtype != np.float32)
        ):
            raise ValueError(f"Invalid {k} layout")
    if camera and (group["frame_idx"].shape != (n,) or group["frame_idx"].dtype.kind not in "iu"):
        raise ValueError("Invalid frame_idx")
    return n, h, w


def check_frame(rgb, z, k, pose, normal):
    if rgb is None or rgb.dtype != np.uint8 or rgb.shape != (*z.shape, 3) or z.ndim != 2:
        raise ValueError("RGB decode or depth alignment failed")
    if not np.isfinite(z).all() or np.any((z < 0) & (z != -1)):
        raise ValueError("Depth must be finite Z metres, 0 invalid or -1 sky")
    h, w = z.shape
    if (
        k.shape != (3, 3)
        or not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 0
        or not np.allclose(k[2], [0, 0, 1])
        or not np.allclose([k[1, 0], k[0, 1]], 0, atol=1e-5)
        or not w / 5 < round(float(k[0, 2])) < 4 * w / 5
        or not h / 5 < round(float(k[1, 2])) < 4 * h / 5
    ):
        raise ValueError("Invalid pinhole intrinsics or unsupported principal point")
    r = pose[:3, :3] if pose.ndim == 2 else None
    if (
        pose.shape != (4, 4)
        or not np.isfinite(pose).all()
        or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-5)
        or not np.allclose(r.T @ r, np.eye(3), atol=1e-3)
        or not np.isclose(np.linalg.det(r), 1, atol=1e-3)
    ):
        raise ValueError("Invalid camera-to-world pose")
    if normal is not None:
        if normal.shape != rgb.shape or not np.isfinite(normal).all():
            raise ValueError("Invalid camera normals")
        if normal.dtype != np.uint8:
            length = np.linalg.norm(normal.astype(np.float32), axis=-1)
            if np.any((length > 1e-4) & (np.abs(length - 1) > 0.02)):
                raise ValueError("Expected unit normals or zero")
