"""Shared calibrated SpatialBench frame decoding and pose normalization."""

import json
import os
import os.path as osp
import cv2
import numpy as np
from wm_common.evaluation.image import imread_cv2

_NON_FRAME_INTRINSIC_FILES = (
    "intrinsic.npy",
    "K_rect.npy",
    "K_distorted.npy",
    "distortion_coeffs.npy",
)
_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".JPG", ".JPEG", ".PNG")
_DEPTH_EXTS = _IMAGE_EXTS + (".exr", ".EXR", ".npy")


def _list_sorted(dir_path, exts):
    if not osp.isdir(dir_path):
        return []
    return sorted(
        osp.join(dir_path, f) for f in os.listdir(dir_path) if f.endswith(exts)
    )


def _decode_depth(path, depth_format, meta):
    """Port of SpatialBench data_readers._decode_depth covering every depth
    encoding present in SB's shipped scene dumps. Shared across all
    dataset_viz `spatialbench_*` loaders (dtu / eth3d / ...); keeping one
    copy avoids per-loader drift when a new scene ships with a format not
    previously seen.

    Raises rather than silently returning zeros so an unknown format is
    caught at load time rather than producing "empty GT" evaluations.
    """
    import re as _re

    if depth_format in ("uint16_png_div1000", "uint16_png_div1000_rectified"):
        raw = cv2.imread(path, cv2.IMREAD_ANYDEPTH)
        return raw.astype(np.float32) / 1000.0

    if depth_format == "uint16_png_div100":
        raw = cv2.imread(path, cv2.IMREAD_ANYDEPTH)
        d = raw.astype(np.float32) / 100.0
        d[raw >= 65500] = 0
        return d

    if depth_format == "uint16_png_div_655.35":
        raw = cv2.imread(path, cv2.IMREAD_ANYDEPTH)
        return raw.astype(np.float32) / 655.35

    if depth_format == "uint16_png_inverse_encoded":
        # OmniWorld-style: depth = decode(raw/65535) * metric_scale; sky if raw > 65500.
        raw = cv2.imread(path, cv2.IMREAD_ANYDEPTH)
        metric_scale = float(meta.get("metric_scale", 1.0))
        depthmap = raw.astype(np.float32) / 65535.0
        near_mask = depthmap < 0.0015
        sky_mask = depthmap > (65500.0 / 65535.0)
        near, far = 1.0, 1000.0
        depthmap = depthmap / (far - depthmap * (far - near)) / 0.004
        invalid = near_mask | sky_mask
        depthmap[invalid] = 0
        depthmap[~invalid] *= metric_scale
        return depthmap

    if depth_format == "npy_float32_meters":
        return np.load(path).astype(np.float32)

    if depth_format == "exr_float32":
        os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
        d = cv2.imread(path, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_UNCHANGED)
        return d.astype(np.float32)

    if depth_format.startswith("float32_binary"):
        # ETH3D and a few others: raw float32 blob with H x W baked into the
        # format string, e.g. 'float32_binary_1024x1536'. Parse the trailing
        # HxW and reshape (mirror BaseReader._decode_depth).
        m = _re.search(r"_(\d+)x(\d+)", depth_format)
        if not m:
            raise ValueError(f"Cannot parse size from depth_format: {depth_format}")
        H, W = int(m.group(1)), int(m.group(2))
        d = np.fromfile(path, dtype=np.float32).reshape(H, W)
        return d

    if depth_format == "none":
        return None

    raise ValueError(f"[spatialbench] Unsupported depth_format: {depth_format}")


def _load_pose(path):
    """Uniformly return (3, 4) float32 cam2world (matches SpatialBench)."""
    p = np.load(path).astype(np.float32)
    if p.shape == (4, 4):
        p = p[:3, :]
    return p


def _apply_pyrep_flip(rgb, depth, K, info):
    """Compensate PyRep's negative fx/fy intrinsics for SpatialBench RLBench data.

    SpatialBench packs RLBench with positive K + a per-frame `flip_lr/flip_ud`
    hint under `meta.pyrep_flip`. This helper mirrors the same operation the
    SB `BaseReader.read_scene` main loop applies before `_postprocess`. It is
    a no-op for datasets without that meta field.

    Args:
        rgb: numpy H x W x 3 uint8 (matches wm_common.evaluation.image.imread_cv2 output)
        depth: numpy H x W float32
        K: numpy 3 x 3 intrinsic (modified out-of-place)
        info: dict with keys `flip_lr` and `flip_ud` (bool-ish)

    Returns:
        (rgb_flipped, depth_flipped, K_flipped)
    """
    H, W = depth.shape[:2]
    K = K.copy()
    if info.get("flip_lr"):
        rgb = np.ascontiguousarray(np.flip(rgb, axis=1))
        depth = np.ascontiguousarray(np.flip(depth, axis=1))
        K[0, 2] = (W - 1) - K[0, 2]
    if info.get("flip_ud"):
        rgb = np.ascontiguousarray(np.flip(rgb, axis=0))
        depth = np.ascontiguousarray(np.flip(depth, axis=0))
        K[1, 2] = (H - 1) - K[1, 2]
    return rgb, depth, K


def _read_frame_sb(
    i,
    rgb_paths,
    depth_paths,
    pose_paths,
    shared_K,
    per_frame_K_paths,
    depth_mask_paths,
    aliasing_mask_paths,
    sky_mask_paths,
    conf_mask_paths,
    meta,
    depth_format,
    has_depth,
    has_pose,
    z_far,
    conf_threshold=0.3,
    use_depth_masks=True,
    use_aliasing_masks=True,
    flip_by_basename=None,
):
    """Read one frame from a SpatialBench per-density scene dump.

    Mirrors the per-iteration body of SpatialBench `BaseReader.read_scene`,
    minus the final `deterministic_resize` (each dataset_viz loader owns
    resizing via `_apply_crop_and_resize`). All ancillary masks (depth /
    aliasing / sky / conf) and RLBench PyRep flip are honoured so that
    every downstream `spatialbench_*` loader can share this one function.

    Returns:
        (rgb_np_uint8, depth_f32, K_f32_3x3, c2w_4x4_f32, impath_str)
    """
    impath = rgb_paths[i]
    rgb = imread_cv2(impath)  # H x W x 3 uint8 RGB

    # ---- Depth ----
    if has_depth:
        if "_registration" in meta:
            from .sevenscenes_depth import read_registered_depth

            depth = read_registered_depth(depth_paths[i], meta["_registration"], i)
        else:
            depth = _decode_depth(depth_paths[i], depth_format, meta)
        depth = depth.astype(np.float32)
        depth[~np.isfinite(depth)] = 0
    else:
        H, W = rgb.shape[:2]
        depth = np.zeros((H, W), dtype=np.float32)

    # ---- depth_masks: 0 -> invalid (SB semantics) ----
    if use_depth_masks and depth_mask_paths and i < len(depth_mask_paths):
        m = cv2.imread(depth_mask_paths[i], cv2.IMREAD_GRAYSCALE)
        if m is not None and m.shape == depth.shape:
            depth[m == 0] = 0

    # ---- aliasing_masks: 0 -> invalid (SB default enabled; hiroom disables) ----
    if use_aliasing_masks and aliasing_mask_paths and i < len(aliasing_mask_paths):
        m = cv2.imread(aliasing_mask_paths[i], cv2.IMREAD_GRAYSCALE)
        if m is not None and m.shape == depth.shape:
            depth[m == 0] = 0

    # ---- conf_masks: threshold-based (Ropedia; uint16/65535 or uint8/255) ----
    if conf_mask_paths and i < len(conf_mask_paths):
        conf_raw = cv2.imread(conf_mask_paths[i], cv2.IMREAD_UNCHANGED)
        if conf_raw is not None and conf_raw.shape == depth.shape:
            denom = 65535.0 if conf_raw.dtype == np.uint16 else 255.0
            conf = conf_raw.astype(np.float32) / denom
            depth[conf < conf_threshold] = 0

    # ---- z_far clipping ----
    depth[depth > z_far] = 0

    # ---- sky_masks: !=0 -> sky (zero out depth) ----
    if sky_mask_paths and i < len(sky_mask_paths):
        sm = cv2.imread(sky_mask_paths[i], cv2.IMREAD_GRAYSCALE)
        if sm is not None and sm.shape == depth.shape:
            depth[sm > 0] = 0

    # ---- Intrinsic ----
    if shared_K is not None:
        K = shared_K.copy()
    else:
        K = np.load(per_frame_K_paths[i]).astype(np.float32)
    K = K[:3, :3].astype(np.float32)

    # ---- Pose ----
    if has_pose and i < len(pose_paths):
        pose34 = _load_pose(pose_paths[i])  # (3, 4)
        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, :] = pose34
    else:
        c2w = np.eye(4, dtype=np.float32)

    # ---- PyRep flip (RLBench-only; no-op otherwise) ----
    if flip_by_basename is not None:
        bn = os.path.splitext(os.path.basename(impath))[0]
        info = flip_by_basename.get(bn)
        if info is not None and (info.get("flip_lr") or info.get("flip_ud")):
            rgb, depth, K = _apply_pyrep_flip(rgb, depth, K, info)

    return rgb, depth, K, c2w, impath


def _prepare_scene_paths_sb(scene_dir):
    """Enumerate the standard SpatialBench per-scene layout and return
    (rgb_paths, depth_paths, pose_paths, shared_K, per_frame_K_paths,
     depth_mask_paths, aliasing_mask_paths, sky_mask_paths, conf_mask_paths,
     meta, depth_format, has_depth, has_pose, flip_by_basename).

    Centralizes directory enumeration + meta parsing + PyRep-flip index
    construction so the 12 spatialbench_* loaders don't each repeat it.
    """
    meta_path = osp.join(scene_dir, "meta.json")
    with open(meta_path, "r") as f:
        meta = json.load(f)
    depth_format = meta.get("depth_format", "none")
    intrinsic_mode = meta.get("intrinsic_mode", "shared")
    has_pose = meta.get("pose", "") != "none"

    rgb_paths = _list_sorted(osp.join(scene_dir, "images"), _IMAGE_EXTS)
    depth_paths = _list_sorted(osp.join(scene_dir, "depths"), _DEPTH_EXTS)
    pose_paths = _list_sorted(osp.join(scene_dir, "poses"), (".npy",))
    depth_mask_paths = _list_sorted(osp.join(scene_dir, "depth_masks"), _IMAGE_EXTS)
    aliasing_mask_paths = _list_sorted(
        osp.join(scene_dir, "aliasing_masks"), _IMAGE_EXTS
    )
    sky_mask_paths = _list_sorted(osp.join(scene_dir, "sky_masks"), _IMAGE_EXTS)
    conf_mask_paths = _list_sorted(osp.join(scene_dir, "conf_masks"), _IMAGE_EXTS)

    intrinsic_dir = osp.join(scene_dir, "intrinsics")
    shared_K = None
    per_frame_K_paths = None
    if intrinsic_mode == "shared":
        shared_K = np.load(osp.join(intrinsic_dir, "intrinsic.npy")).astype(np.float32)
    else:
        per_frame_K_paths = [
            p
            for p in _list_sorted(intrinsic_dir, (".npy",))
            if osp.basename(p) not in _NON_FRAME_INTRINSIC_FILES
        ]

    if meta.get("source_dataset") == "7scenes":
        from .sevenscenes_depth import RGB_K, load_registration

        registration = load_registration(meta, shared_K, len(depth_paths))
        if registration is not None:
            meta["_registration"] = registration
            shared_K = RGB_K
        # The packed validity mask belongs to the original depth grid.
        depth_mask_paths = []

    has_depth = depth_format != "none" and bool(depth_paths)

    # PyRep flip metadata (RLBench-specific; SB packs positive K + per-frame
    # {flip_lr, flip_ud} under meta.pyrep_flip). Absent in every other dataset.
    pyrep_flip_list = meta.get("pyrep_flip")
    flip_by_basename = (
        {it["basename"]: it for it in pyrep_flip_list} if pyrep_flip_list else None
    )

    return (
        rgb_paths,
        depth_paths,
        pose_paths,
        shared_K,
        per_frame_K_paths,
        depth_mask_paths,
        aliasing_mask_paths,
        sky_mask_paths,
        conf_mask_paths,
        meta,
        depth_format,
        has_depth,
        has_pose,
        flip_by_basename,
    )


def normalize_gt_poses_sb_style(views):
    """Reproduce SpatialBench BaseAdapter.normalize_camera_extrinsics_and_points
    WITHOUT mutating the input views.

    Given a list of view dicts (with ``camera_poses`` in ORIGINAL c2w and
    ``depthmap`` in ORIGINAL meter scale), returns:

        gt_w2c_norm: (N, 3, 4) float32 -- world-to-camera poses with
            * frame 0 pinned to identity
            * translations divided by mean valid-point distance
            measured in the frame-0 world frame

    This is exactly the ``gt_w2c_norm`` that SB feeds into
    ``compute_pose_metrics`` (racc / tacc / auc), regardless of which
    adapter is being evaluated. Non-mutating so trajectory / depth /
    pointcloud paths that need the ORIGINAL scene["extrinsic"] and
    scene["depth"] are unaffected.
    """
    N = len(views)
    if N == 0:
        return np.zeros((0, 3, 4), dtype=np.float32)

    # ---- Gather c2w (N,4,4) and derive w2c (N,4,4). ----
    c2w = np.stack(
        [np.asarray(v["camera_poses"], dtype=np.float32) for v in views], axis=0
    )
    w2c = np.zeros_like(c2w)
    for i in range(N):
        R = c2w[i, :3, :3]
        t = c2w[i, :3, 3]
        w2c[i, :3, :3] = R.T
        w2c[i, :3, 3] = -R.T @ t
        w2c[i, 3, 3] = 1.0

    # ---- Step 1: right-multiply by inv(w2c[0]) == c2w[0] so w2c[0]=I. ----
    inv0 = c2w[0].copy()
    new_w2c = np.einsum("nij,jk->nik", w2c, inv0)  # (N,4,4)

    # ---- Step 2: build corresponding new_c2w for point-distance scale calc. ----
    new_c2w = np.zeros_like(new_w2c)
    for i in range(N):
        R = new_w2c[i, :3, :3]
        t = new_w2c[i, :3, 3]
        new_c2w[i, :3, :3] = R.T
        new_c2w[i, :3, 3] = -R.T @ t
        new_c2w[i, 3, 3] = 1.0

    # ---- Step 3: avg scale from valid depth pixels (union across frames). ----
    dist_sum = 0.0
    valid_count = 0.0
    for i, v in enumerate(views):
        depth = np.asarray(v["depthmap"], dtype=np.float32)
        K = np.asarray(v["camera_intrs"], dtype=np.float32)
        H, W = depth.shape[:2]
        valid = np.isfinite(depth) & (depth > 1e-6)
        if not valid.any():
            continue
        u, w_ = np.meshgrid(np.arange(W), np.arange(H))
        z = depth
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        X = (u - cx) / max(float(fx), 1e-8) * z
        Y = (w_ - cy) / max(float(fy), 1e-8) * z
        Xcam = np.stack([X, Y, z], axis=-1)  # (H,W,3)
        R = new_c2w[i, :3, :3]
        t = new_c2w[i, :3, 3]
        Xw = np.einsum("ij,hwj->hwi", R, Xcam) + t  # (H,W,3)
        d = np.linalg.norm(Xw, axis=-1)  # (H,W)
        dist_sum += float((d * valid.astype(np.float32)).sum())
        valid_count += float(valid.sum())

    if valid_count > 0:
        avg_scale = float(np.clip(dist_sum / (valid_count + 1e-3), 1e-6, 1e6))
    else:
        avg_scale = 1.0

    # ---- Step 4: divide w2c translations by avg_scale (SB-native step). ----
    new_w2c[:, :3, 3] /= avg_scale

    return new_w2c[:, :3, :].astype(np.float32).copy()
