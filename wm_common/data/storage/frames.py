"""Decode RGB-D frames without selecting views, cropping or modifying source files."""
import cv2
import numpy as np

from wm_common.data.normals import decode_normal
from wm_common.utils.depth import depth_edge

from .schema import fields, rgb_field


class CorruptRGB(ValueError):
    """Allow native loaders to skip a corrupt image without swallowing shape errors."""


def _align(array, rgb):
    h, w = rgb.shape[:2]
    if array.shape[:2] == (h, w):
        return array
    if array.dtype == np.float16:
        array = array.astype(np.float32)
    return cv2.resize(array, (w, h), interpolation=cv2.INTER_NEAREST)


class FrameReader:
    """Bind datasets once per open stream. The caller owns the H5 handle."""

    def __init__(self, group, *, normals=True, depth=True, rgb_key=None,
                 depth_key=None, normal_key=None, align=False):
        self.rgb = group[rgb_key or rgb_field(group)]
        self.xperience = group.attrs.get("dataset_name", "").lower() == "xperience"
        self.confidence = group.get("confidence") if self.xperience else None
        default_depth, default_normal = fields(group)
        depth_key = depth_key or default_depth
        normal_key = normal_key or default_normal
        self.align = align
        self.shape = group.get("hw")
        if "depth_shape" in group and (depth_key == "depth_flat" or depth_key not in group):
            self.shape = group["depth_shape"]
            depth_key = "depth_flat" if "depth_flat" in group else "depth_clean_flat"
        self.megadepth_x = group.attrs.get("dataset_name", "").lower() == "megadepth_x"
        if "moge_normal_flat" in group and (self.megadepth_x or "moge_normal_shape" in group):
            normal_key = "moge_normal_flat"
        self.normal_shape = group.get("moge_normal_shape") if normal_key == "moge_normal_flat" else None
        self.depth = group[depth_key] if depth else None
        self.normal = group.get(normal_key) if normals else None
        self.cubemap = normal_key == "normalmap" and "face_idx" in group
        self.enhanced = normal_key in ("moge_normal", "moge_normal_flat") or bool(group.attrs.get("enhanced_normal", False))
        self.enhanced |= group.attrs.get("normal_source") == "moge"

    def _moge_map(self, raw, index, rgb):
        if not raw.size or self.normal_shape is None:
            return None
        h, w, channels = map(int, self.normal_shape[index])
        if h <= 0 or w <= 0 or channels != 3 or raw.size != h * w * channels:
            raise ValueError(f"Invalid MoGe normal shape at frame {index}")
        return _align(raw.reshape(h, w, channels), rgb)

    def read_raw(self, index, *, encoded=None, conf_threshold=51, far_clamp_m=4, edge_rtol=0.04):
        """Align geometry while preserving stored normal codes for conversion and audit."""
        if encoded is None:
            encoded = np.asarray(self.rgb[index], dtype=np.uint8)
        bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if bgr is None:
            raise CorruptRGB(f"Corrupt RGB frame {index} in {self.rgb.name}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        z = np.asarray(self.depth[index], dtype=np.float32) if self.depth is not None else None
        normal = self.normal[index] if self.normal is not None else None
        if self.xperience and z is not None:
            np.nan_to_num(z, copy=False, posinf=0, neginf=0)
            if self.confidence is not None and conf_threshold > 0:
                z[self.confidence[index] < conf_threshold] = 0
            z = _align(z, rgb)
            if far_clamp_m > 0:
                z[z > far_clamp_m] = 0
            if edge_rtol > 0:
                z[depth_edge(z, edge_rtol)] = 0
        if self.shape is not None:
            h, w = map(int, self.shape[index])
            if h <= 0 or w <= 0:
                raise ValueError(f"Invalid frame shape at {index}")
            if z is not None:
                z = z.reshape(h, w)
            if self.megadepth_x:
                # Depth and MoGe maps have independent shapes. Preserve zero sentinels.
                if z is not None:
                    z = _align(z, rgb)
                    np.nan_to_num(z, copy=False, posinf=0, neginf=0)
                    z[z < 0] = 0
                if normal is not None:
                    normal = self._moge_map(normal, index, rgb)
            elif normal is not None:
                if self.normal_shape is not None:
                    normal = self._moge_map(normal, index, rgb)
                else:
                    normal = normal.reshape(h, w, 3)
        if self.align:
            if z is not None:
                z = _align(z, rgb)
            if normal is not None:
                normal = _align(normal, rgb)
        if (z is not None and z.shape != rgb.shape[:2]) or (normal is not None and normal.shape != rgb.shape):
            raise ValueError(f"Misaligned RGB-D frame {index} in {self.rgb.name}")
        return rgb, z, normal

    def read(self, index, *, encoded=None, midair=False, edge_rtol=0.1, normalize_float=False, legacy=False):
        rgb, z, normal = self.read_raw(index, encoded=encoded)
        if midair and z is not None:
            np.nan_to_num(z, copy=False, posinf=0, neginf=0)
            z[z == -1] = 0
            if edge_rtol is not None and (z > 0).any():
                z[depth_edge(z, rtol=edge_rtol)] = 0
        if normal is not None and self.cubemap and not legacy:
            if z is not None:
                np.nan_to_num(z, copy=False, posinf=0, neginf=0)
            normal = decode_normal(normal, z, min_length=1e-6)
        elif normal is not None:
            normal = decode_normal(normal, z if midair or self.megadepth_x else None,
                                   normalize_float=self.megadepth_x or normalize_float)
        return rgb, z, normal


def read_frame(f, i, mask_name=None):
    """Read a dense or variable-resolution frame with an optional categorical mask."""
    rgb, depth, normal = FrameReader(f).read(i)
    if mask_name is None:
        return rgb, depth, normal
    mask = None
    if mask_name in f:
        mask = np.asarray(f[mask_name][i], dtype=np.uint8).reshape(depth.shape)
    return rgb, depth, normal, mask

def read_sparse_frame(reader, index, edge_rtol=0):
    """Align sparse points to RGB, retaining dense MoGe supervision off the points."""
    rgb, depth, normal = reader.read(index, normalize_float=True)
    if depth is None:
        depth = np.zeros(rgb.shape[:2], dtype=np.float32)
    else:
        depth[~np.isfinite(depth) | (depth <= 0)] = 0
        if edge_rtol > 0 and depth.any():
            dy = np.abs(np.diff(depth, axis=0, prepend=depth[:1]))
            dx = np.abs(np.diff(depth, axis=1, prepend=depth[:, :1]))
            scale = np.where(depth == 0, 1, depth)
            depth[(dy / scale > edge_rtol) | (dx / scale > edge_rtol)] = 0
    return rgb, depth, normal


# Relative edge threshold, then far clamp in metres. Sparse depth skips the edge pass.
DRIVING_DEPTH = {
    "a2d2": (0.05, 90), "card": (0.05, 90), "ddad": (0.05, 200),
    "dsec": (0.01, 55), "pandaset": (0.05, 200), "waymo_v2": (0.05, 75),
    "kitscenes": (0.05, 150), "kitti360": (0.05, 80), "adt": (0.1, 20),
}


def clean_depth(depth, edge_rtol, far):
    """Filter dense edges before distance clipping. Never mask enhanced normals here."""
    if edge_rtol and edge_rtol > 0:
        depth[depth_edge(depth, rtol=edge_rtol)] = 0
    if far and far > 0:
        depth[depth > far] = 0
    return depth


def read_temporal(reader, source, index, *, encoded=None, mask_background=False):
    """Apply the native temporal recipe before camera transforms and crop."""
    group = reader.rgb.parent
    if source in ("bedlam", "urbanscene3d"):
        rgb, z, raw = reader.read_raw(index, encoded=encoded)
        normal = None
        if raw is not None:
            if source == "bedlam":
                normal = decode_normal(raw, z, min_length=1e-6)
            else:
                normal = raw.astype(np.float32)
                normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-6)
    else:
        rgb, z, normal = reader.read(index, encoded=encoded, midair=source == "midair")
    if z is None:
        return rgb, z, normal
    np.nan_to_num(z, copy=False, posinf=0, neginf=0)
    if source in DRIVING_DEPTH:
        edge, far = DRIVING_DEPTH[source]
        clean_depth(z, None if group.attrs.get("depth_source") == "velodyne" else edge, far)
    elif source == "droid":
        # DROID computes the edge mask on already-clipped sensor depth.
        z[z > 1.5] = 0
        clean_depth(z, 0.05, None)
    elif source == "omnigame":
        z[z > 600] = 0
    elif source == "gtasfm":
        z[z < 0] = 0
    elif source in ("co3d", "wildrgbd") and mask_background and "obj_mask" in group:
        z[np.asarray(group["obj_mask"][index]).reshape(z.shape) == 0] = 0
    return rgb, z, normal
