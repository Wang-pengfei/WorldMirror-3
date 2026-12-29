#!/usr/bin/env python3
# --------------------------------------------------------
# Shared helpers for packing file-based MultiViewDataset scenes into per-scene
# HDF5 files (one H5 per scene). Used by native multi-view packers.
#
# Design contract:
#   * Store data at the NATIVE / PRE-CROP stage. The runtime H5 loader reads
#     these back and calls self._apply_crop_and_resize(...) UNCHANGED, so the
#     aug_crop / aspect_ratio randomness is preserved bit-for-bit vs the source.
#   * RGB  -> JPEG-95 vlen[uint8]            (lossy; q90 floors ~38 dB on
#                                             textured synthetic, so we use q95)
#   * depth-> float16  [N,H,W] chunked       (metres, sky=-1, invalid=0)
#   * normal (OPTIONAL, pre-computed) -> uint8 [N,H,W,3] chunked. We store the
#     surface normal at pack time so the loader can pass normalmap= into
#     _apply_crop_and_resize and SKIP the per-call Depth2Normal compute (latency
#     win). Two provenance modes, recorded in attrs["normal_source"]:
#       "depth2normal" : computed here from the cleaned native depth with the
#                        SAME wm_common.utils.normals.Depth2Normal the base class
#                        uses (deterministic, CPU) -> identical to runtime calc.
#       "moge"         : copied from the dataset's own moge_normal/*.npy files.
#   * intrinsics/poses -> float32, uncompressed (tiny).
#
# Compression: hdf5plugin.Blosc2(cname='zstd', clevel=3) for the float16/uint8
# stacks; chunks=(1, ...) so reading frame i decompresses only frame i.
#
# Default to atomic replacement on POSIX filesystems. Select "inplace" for
# filesystems without rename support. Both modes verify the num_frames attr.
# --------------------------------------------------------
import os

# Avoid a full BLAS thread pool per process when packing scenes in parallel.
# Explicit thread-count overrides from the caller still take precedence.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import os.path as osp
import time

import hdf5plugin  # noqa: F401  (registers Blosc2 with libhdf5 BEFORE h5py)
import h5py
import numpy as np
import cv2

cv2.setNumThreads(1)   # OpenCV also defaults to a big thread pool per process

# ---- packing constants ------------------------------------------------------
COMPRESSION = hdf5plugin.Blosc2(cname="zstd", clevel=3)
JPEG_QUALITY = 95              # q90 floored at ~38 dB on textured synthetic
                               # (TartanAir); q95 -> ~40 dB, still << PNG size.
FLOAT16_MAX = 60000.0          # clip before astype(float16) to avoid +inf
FORMAT_VERSION = 1

VALID_NORMAL_SOURCES = ("depth2normal", "moge", "none")


# -----------------------------------------------------------------------------
# RGB / depth / normal element encoders
# -----------------------------------------------------------------------------
def encode_jpeg(rgb_uint8, quality=JPEG_QUALITY):
    """RGB [H,W,3] uint8 -> JPEG (quality=JPEG_QUALITY) byte vector (np.uint8).

    cv2.imencode expects BGR; the runtime loader does imdecode->cvtColor back to
    RGB (mirrors imread_cv2 semantics), so we encode from BGR here.
    """
    if rgb_uint8.dtype != np.uint8:
        rgb_uint8 = np.clip(rgb_uint8, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR)
    ok, jpeg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("cv2.imencode('.jpg', ...) failed")
    return np.frombuffer(jpeg.tobytes(), dtype=np.uint8)


def clamp_f16(depth):
    """Clamp a float depth map into the float16-safe range and kill non-finite.

    Preserves the -1 sky sentinel and 0 invalid; only guards the upper overflow
    (float16 overflows above 65504; e.g. mm-depth / 1e10 sentinels -> inf).
    """
    d = np.nan_to_num(depth.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(d, -1.0, FLOAT16_MAX).astype(np.float16)


# -----------------------------------------------------------------------------
# Normal encoding (uint8). A unit normal [-1,1] is high-entropy 3-channel data
# that Blosc2 compresses only ~3x (vs ~6x for depth), so storing it as float16
# costs ~5x the depth size. Encoding [-1,1] -> round((n*0.5+0.5)*255) uint8 halves
# that at ~1.1deg median angular error (negligible vs the float16-depth ripple).
# Invalid/edge pixels (0 in [-1,1]) map to 128.
# -----------------------------------------------------------------------------
def encode_normal_u8(normal_f32):
    """Unit normal [H,W,3] in [-1,1] -> uint8 [H,W,3] in [0,255]."""
    n = np.nan_to_num(normal_f32.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    n = np.clip(n, -1.0, 1.0)
    return np.round((n * 0.5 + 0.5) * 255.0).clip(0, 255).astype(np.uint8)


def decode_normal_u8(buf_u8, depth=None):
    """uint8 [H,W,3] -> unit normal [H,W,3] float32 in [-1,1]; renormalize + mask.

    If `depth` is given, pixels with depth<=0 are zeroed (sky/invalid). Mirrors the
    loader-side decode for the precomputed-normal path."""
    n = buf_u8.astype(np.float32) / 255.0 * 2.0 - 1.0
    mag = np.linalg.norm(n, axis=-1, keepdims=True)
    valid = mag > 0.2   # invalid/zero normals encode to 128 -> ~0 mag; keep them 0
    n = np.where(valid, n / np.where(mag > 1e-6, mag, 1.0), 0.0).astype(np.float32)
    if depth is not None:
        n[depth <= 0] = 0.0
    return n


# -----------------------------------------------------------------------------
# Pre-computed normal: reuse the EXACT base-class Depth2Normal so the stored
# normal equals what _apply_crop_and_resize would compute at runtime.
# Use native depth with scale=1.0 and the positive-depth mask.
# -----------------------------------------------------------------------------
_DEPTH2NORMAL = None


def _get_depth2normal():
    global _DEPTH2NORMAL
    if _DEPTH2NORMAL is None:
        # Imported lazily so packers that pass normal_source="moge"/"none" don't
        # need torch. One instance per process (ProcessPoolExecutor-safe).
        import torch
        torch.set_num_threads(1)        # pin torch intra-op threads (see module top)
        from wm_common.utils.normals import Depth2Normal
        _DEPTH2NORMAL = Depth2Normal()
    return _DEPTH2NORMAL


def compute_normal_native(depth_clean, intrinsics):
    """Compute the surface normal from a cleaned NATIVE depth map + native K.

    Mirrors multiview_dataset._apply_crop_and_resize exactly (CPU, scale=1.0,
    masks = depth>0), returning [H,W,3] float32 in the camera/OpenCV frame.
    Invalid pixels follow the base-class behaviour (0 where depth<=0).
    """
    import torch

    d2n = _get_depth2normal()
    depth_t = torch.from_numpy(np.ascontiguousarray(depth_clean)).float()
    depth_t = depth_t.unsqueeze(0).unsqueeze(0)                 # [1,1,H,W]
    K_t = torch.from_numpy(np.ascontiguousarray(intrinsics)).float().unsqueeze(0)  # [1,3,3]
    masks_t = (depth_t > 0).bool()
    with torch.no_grad():
        normals, _ = d2n(depth_t, K_t, masks_t, scale=1.0)      # [1,3,H,W]
        normalmap = normals.squeeze(0).permute(1, 2, 0).cpu().numpy()  # [H,W,3]
    return normalmap.astype(np.float32)


# -----------------------------------------------------------------------------
# Standard per-scene H5 writer
# -----------------------------------------------------------------------------
def write_scene_h5(
    out_path,
    rgb_list,                 # list[np.uint8 [H,W,3]] (RGB)  -- native res
    depth_list,               # list[np.float32 [H,W]] cleaned (metres, sky=-1, invalid=0)
    intrinsics_list,          # list[np.float32 [3,3]]
    poses_list,               # list[np.float32 [4,4]] c2w OpenCV
    dataset_name,
    *,
    normal_list=None,         # optional list[np.float32 [H,W,3]] pre-computed
    normal_source="none",     # "depth2normal" | "moge" | "none"
    frame_names=None,         # optional list[str] (stored for loader image-name parity)
    extra_attrs=None,         # optional dict -> f.attrs (JSON-encode nested via meta_json upstream)
    extra_frame_datasets=None,  # optional dict[str, array[N,...]] (small metadata)
    depth_dataset_name="depth",  # override for legacy-compatible schemas
    masks_list=None,          # optional list[np.uint8 [H,W]] binary mask (e.g. obj_mask)
    masks_name="obj_mask",    # H5 dataset name for the extra mask
    fs="posix",                 # "posix" (tmp->rename) | "inplace"
):
    """Write ONE scene's frames into a per-scene H5 using the standard schema.

    All frames in a scene must share H,W (Category A/B). Variable-resolution
    datasets (Category C) need the vlen layout and a different writer.
    """
    assert normal_source in VALID_NORMAL_SOURCES, normal_source
    N = len(rgb_list)
    assert N > 0, f"empty scene {out_path}"
    assert len(depth_list) == len(intrinsics_list) == len(poses_list) == N
    H, W = depth_list[0].shape
    if normal_list is not None:
        assert len(normal_list) == N
    if masks_list is not None:
        assert len(masks_list) == N
    if extra_frame_datasets:
        for name, values in extra_frame_datasets.items():
            assert len(values) == N, (
                f"extra frame dataset {name!r} has {len(values)} records; expected {N}"
            )

    out_path = str(out_path)
    os.makedirs(osp.dirname(out_path) or ".", exist_ok=True)

    def _do_write(target):
        with h5py.File(target, "w") as f:
            f.attrs["num_frames"] = N
            f.attrs["height"] = int(H)
            f.attrs["width"] = int(W)
            f.attrs["dataset_name"] = dataset_name
            f.attrs["format_version"] = FORMAT_VERSION
            f.attrs["normal_source"] = normal_source
            if normal_list is not None:
                f.attrs["normal_encoding"] = "uint8"   # [-1,1] -> round((n*0.5+0.5)*255)
            if extra_attrs:
                for k, v in extra_attrs.items():
                    f.attrs[k] = v

            dt_u8 = h5py.vlen_dtype(np.dtype("uint8"))
            rgb_ds = f.create_dataset("rgb", shape=(N,), dtype=dt_u8)
            depth_ds = f.create_dataset(
                depth_dataset_name, shape=(N, H, W), dtype=np.float16,
                chunks=(1, H, W), **COMPRESSION,
            )
            K_ds = f.create_dataset("intrinsics", shape=(N, 3, 3), dtype=np.float32)
            P_ds = f.create_dataset("poses", shape=(N, 4, 4), dtype=np.float32)
            if normal_list is not None:
                # uint8-encoded normal (half the float16 size, ~1.1deg error).
                normal_ds = f.create_dataset(
                    "normal", shape=(N, H, W, 3), dtype=np.uint8,
                    chunks=(1, H, W, 3), **COMPRESSION,
                )
            if masks_list is not None:
                mask_ds = f.create_dataset(
                    masks_name, shape=(N, H, W), dtype=np.uint8,
                    chunks=(1, H, W), **COMPRESSION,
                )
            if frame_names is not None:
                f.create_dataset(
                    "frame_names",
                    data=np.array([str(s) for s in frame_names], dtype=object),
                    dtype=h5py.string_dtype(encoding="utf-8"),
                )
            if extra_frame_datasets:
                for name, values in extra_frame_datasets.items():
                    if name in f:
                        raise ValueError(f"duplicate H5 dataset name: {name}")
                    value_array = np.asarray(values)
                    if value_array.dtype.kind in ("O", "S", "U"):
                        f.create_dataset(
                            name,
                            data=np.array([str(v) for v in values], dtype=object),
                            dtype=h5py.string_dtype(encoding="utf-8"),
                        )
                    else:
                        f.create_dataset(name, data=value_array)

            for i in range(N):
                rgb_ds[i] = encode_jpeg(rgb_list[i])
                depth_ds[i] = clamp_f16(depth_list[i])
                K_ds[i] = intrinsics_list[i].astype(np.float32)
                P_ds[i] = poses_list[i].astype(np.float32)
                if normal_list is not None:
                    normal_ds[i] = encode_normal_u8(normal_list[i])
                if masks_list is not None:
                    mask_ds[i] = np.asarray(masks_list[i], dtype=np.uint8)
            f.flush()

    if fs == "posix":
        tmp = out_path + f".tmp.{os.getpid()}"
        try:
            _do_write(tmp)
            os.replace(tmp, out_path)
        except BaseException:
            if osp.exists(tmp):
                try:
                    os.remove(tmp)
                except Exception:
                    pass
            raise
    else:  # Direct writes for filesystems without atomic rename.
        if osp.exists(out_path):
            try:
                os.remove(out_path)
            except Exception:
                pass
        try:
            _do_write(out_path)
        except BaseException:
            if osp.exists(out_path):
                try:
                    os.remove(out_path)
                except Exception:
                    pass
            raise

    # Non-fatal post-write verify (read-after-write stat lag != corruption).
    for _ in range(8):
        try:
            with h5py.File(out_path, "r", locking=False) as fc:
                assert int(fc.attrs["num_frames"]) == N
            return True
        except (OSError, FileNotFoundError, AssertionError):
            time.sleep(2.0)
    print(f"[h5_common] WARN post-write verify lagged (file written OK): {out_path}")
    return False


def should_skip(out_path, expected_frames, require_normal=False):
    """True iff a COMPLETE H5 already exists (verify num_frames, not path-exists).

    When require_normal=True, ALSO require a stored uint8 normal (dataset present
    + normal_encoding=="uint8"). This prevents skipping a pre-existing legacy H5
    that has the right frame count but NO precomputed normal (the re-pack target).
    """
    out_path = str(out_path)
    if not osp.exists(out_path):
        return False
    try:
        with h5py.File(out_path, "r", locking=False) as f:
            if int(f.attrs.get("num_frames", -1)) != expected_frames:
                return False
            if require_normal:
                has_norm = ("normal" in f) or ("normalmap" in f) or ("moge_normal" in f)
                if not (has_norm and f.attrs.get("normal_encoding") == "uint8"):
                    return False
            return True
    except Exception:
        return False


# -----------------------------------------------------------------------------
# Variable-resolution (Category C) per-scene H5 writer.
# Frames within one scene may have DIFFERENT H,W (MegaDepth/CO3D/ARKit/ScanNet++
# /MapFree/WildRGBD). depth & normal are stored FLAT as vlen + a per-frame hw
# array; the loader reshapes on read. rgb stays JPEG vlen (carries its own H,W).
# intrinsics/poses are fixed-shape. Optional extra vlen masks (e.g. sky) too.
# -----------------------------------------------------------------------------
def write_scene_h5_vlen(
    out_path,
    rgb_list,                 # list[np.uint8 [Hi,Wi,3]] (RGB), native per-frame
    depth_list,               # list[np.float32 [Hi,Wi]] cleaned
    intrinsics_list,          # list[np.float32 [3,3]]
    poses_list,               # list[np.float32 [4,4]] c2w
    dataset_name,
    *,
    normal_list=None,         # optional list[np.float32 [Hi,Wi,3]]
    normal_source="none",
    frame_names=None,
    extra_attrs=None,
    masks_list=None,          # optional list[np.uint8 [Hi,Wi]] binary {0,1}
    masks_name="obj_mask",    # H5 dataset name for the extra mask (vlen uint8)
    fs="posix",
):
    """Per-scene H5 with PER-FRAME resolution (vlen depth/normal + hw array).

    Optional masks_list stores a per-frame binary mask (e.g. CO3D/WildRGBD object
    mask) as vlen uint8 under `masks_name`; the loader reshapes it via hw and
    applies it at runtime to reproduce the source's mask_bg behaviour.
    """
    assert normal_source in VALID_NORMAL_SOURCES, normal_source
    N = len(rgb_list)
    assert N > 0, f"empty scene {out_path}"
    assert len(depth_list) == len(intrinsics_list) == len(poses_list) == N
    if normal_list is not None:
        assert len(normal_list) == N
    if masks_list is not None:
        assert len(masks_list) == N
    out_path = str(out_path)
    os.makedirs(osp.dirname(out_path) or ".", exist_ok=True)

    def _do_write(target):
        with h5py.File(target, "w") as f:
            f.attrs["num_frames"] = N
            f.attrs["dataset_name"] = dataset_name
            f.attrs["format_version"] = FORMAT_VERSION
            f.attrs["normal_source"] = normal_source
            f.attrs["variable_resolution"] = 1
            if normal_list is not None:
                f.attrs["normal_encoding"] = "uint8"
            if extra_attrs:
                for k, v in extra_attrs.items():
                    f.attrs[k] = v

            dt_u8 = h5py.vlen_dtype(np.dtype("uint8"))
            dt_f16 = h5py.vlen_dtype(np.dtype("float16"))
            # NOTE: Blosc2 (the fixed-shape COMPRESSION filter) SEGFAULTS on vlen
            # datasets — it cannot chunk-compress variable-length elements. Use
            # h5py's built-in lzf for the vlen depth/normal/mask instead.
            VLEN_COMP = {"compression": "lzf"}
            rgb_ds = f.create_dataset("rgb", shape=(N,), dtype=dt_u8)
            depth_ds = f.create_dataset("depth", shape=(N,), dtype=dt_f16, **VLEN_COMP)
            hw_ds = f.create_dataset("hw", shape=(N, 2), dtype=np.int32)
            K_ds = f.create_dataset("intrinsics", shape=(N, 3, 3), dtype=np.float32)
            P_ds = f.create_dataset("poses", shape=(N, 4, 4), dtype=np.float32)
            if normal_list is not None:
                # uint8-encoded normal stored flat as vlen (reshape via hw on read)
                normal_ds = f.create_dataset("normal", shape=(N,), dtype=dt_u8, **VLEN_COMP)
            if masks_list is not None:
                mask_ds = f.create_dataset(masks_name, shape=(N,), dtype=dt_u8, **VLEN_COMP)
            if frame_names is not None:
                f.create_dataset(
                    "frame_names",
                    data=np.array([str(s) for s in frame_names], dtype=object),
                    dtype=h5py.string_dtype(encoding="utf-8"),
                )

            for i in range(N):
                d = depth_list[i]
                H, W = d.shape
                rgb_ds[i] = encode_jpeg(rgb_list[i])
                depth_ds[i] = clamp_f16(d).reshape(-1)
                hw_ds[i] = (int(H), int(W))
                K_ds[i] = intrinsics_list[i].astype(np.float32)
                P_ds[i] = poses_list[i].astype(np.float32)
                if normal_list is not None:
                    normal_ds[i] = encode_normal_u8(normal_list[i]).reshape(-1)
                if masks_list is not None:
                    mask_ds[i] = np.asarray(masks_list[i], dtype=np.uint8).reshape(-1)
            f.flush()

    if fs == "posix":
        tmp = out_path + f".tmp.{os.getpid()}"
        try:
            _do_write(tmp)
            os.replace(tmp, out_path)
        except BaseException:
            if osp.exists(tmp):
                try:
                    os.remove(tmp)
                except Exception:
                    pass
            raise
    else:
        if osp.exists(out_path):
            try:
                os.remove(out_path)
            except Exception:
                pass
        try:
            _do_write(out_path)
        except BaseException:
            if osp.exists(out_path):
                try:
                    os.remove(out_path)
                except Exception:
                    pass
            raise

    for _ in range(8):
        try:
            with h5py.File(out_path, "r", locking=False) as fc:
                assert int(fc.attrs["num_frames"]) == N
            return True
        except (OSError, FileNotFoundError, AssertionError):
            time.sleep(2.0)
    print(f"[h5_common] WARN post-write verify lagged (file written OK): {out_path}")
    return False


def read_vlen_frame(f, i, mask_name=None):
    """Read frame i from a variable-resolution H5: (rgb_uint8_RGB, depth, normal_or_None).

    depth/normal are reshaped from vlen using the stored hw. rgb is JPEG-decoded
    to RGB. K/pose are read by the caller directly (fixed-shape). If mask_name is
    given and present, also returns a 4th element: the binary mask [H,W] uint8
    (else the 4th element is None)."""
    H, W = (int(x) for x in f["hw"][i])
    rgb_bgr = cv2.imdecode(np.asarray(f["rgb"][i]), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    depth = np.asarray(f["depth"][i], dtype=np.float32).reshape(H, W)
    normal = None
    if "normal" in f:
        raw = np.asarray(f["normal"][i])
        if raw.dtype == np.uint8:
            # uint8-encoded unit normal -> [-1,1] + renormalize + mask sky/invalid
            normal = decode_normal_u8(raw.reshape(H, W, 3))
        else:
            normal = np.asarray(raw, dtype=np.float32).reshape(H, W, 3)
    if mask_name is None:
        return rgb, depth, normal
    mask = None
    if mask_name in f:
        mask = np.asarray(f[mask_name][i], dtype=np.uint8).reshape(H, W)
    return rgb, depth, normal, mask
