#!/usr/bin/env python3
# --------------------------------------------------------
# Pack SAIL-VOS 3D into per-(split, scene) HDF5 files for fast multi-view
# training. ONE H5 = ONE scene. Mirrors the source loader
# `SailVos_Multi` exactly by
# IMPORTING its decode helpers (NDC z-buffer * P_inv -> metric, YAML camera ->
# OpenCV c2w) so the stored depth/K/pose are bit-identical to the source path.
#
# SAIL-VOS is synthetic (GTA-V), dense metric depth -> NORMAL is precomputed
# framework Depth2Normal on the cleaned float32 depth, stored uint8
# (normal_source="depth2normal"). The old H5 had NO normal
# (has_moge_normal=False -> loader computed online); this re-pack adds it.
#
# Output H5 schema == h5_common.write_scene_h5 standard:
#   attrs: num_frames,height,width,dataset_name="sailvos",format_version,
#          normal_source="depth2normal",normal_encoding="uint8",is_metric=True,split
#   rgb         vlen[uint8] JPEG-95
#   depth       float16 [N,800,1280] metric m (0 = sky/invalid)  Blosc2-zstd-3
#   normal      uint8   [N,800,1280,3]                           Blosc2-zstd-3
#   intrinsics  float32 [N,3,3]  OpenCV K (cx=640,cy=400)
#   poses       float32 [N,4,4]  c2w OpenCV
#   frame_names str[N]  (basename, no ext)
#
# Layout: {OUT}/{split}/<scene>.h5  (matches the existing sailvos_h5 loader).
# Target FS: fs="posix" (tmp.{pid} + os.replace).
# --------------------------------------------------------
import argparse
import os
import os.path as osp
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import cv2
import numpy as np

cv2.setNumThreads(1)

from . import h5_common

# Reuse the SOURCE loader's decode helpers so depth/K/pose are byte-identical.
import ast

_IMG_W, _IMG_H = 1280, 800
_SKY_SENTINEL = 24e-5
_DEPTH_SCALE = 6.0
_DEPTH_OFFSET = 4e-5

_MOD_INNER = {
    "images": ("images", ".bmp"),
    "depth": ("depth", ".npy"),
    "camera": ("camera", ".yaml"),
    "rage_matrices": ("rage_matrices", ".npz"),
}


def _parse_camera_yaml(path):
    """Parse SAIL-VOS camera YAML; return (K[3,3], Rt[3,4])."""
    K_rows, Rt_rows, target = [], [], None
    with open(path, "r") as f:
        for line in f:
            s = line.rstrip()
            if s.startswith("K:"):
                target = K_rows
            elif s.startswith("Rt:"):
                target = Rt_rows
            elif s.startswith("- ") and target is not None:
                target.append(ast.literal_eval(s[2:].strip()))
    K = np.asarray(K_rows, dtype=np.float64)
    Rt = np.asarray(Rt_rows, dtype=np.float64)
    if K.shape != (3, 3) or Rt.shape != (3, 4):
        raise ValueError(f"Bad SAIL-VOS camera YAML at {path}: K={K.shape} Rt={Rt.shape}")
    return K, Rt


def _yaml_camera_to_opencv(K_yaml, Rt_yaml):
    """Convert SAIL-VOS YAML (K, Rt) -> OpenCV K[3,3] + c2w[4,4] float32."""
    fx, fy = float(K_yaml[0, 0]), float(K_yaml[1, 1])
    K = np.array([[fx, 0.0, _IMG_W / 2.0],
                  [0.0, fy, _IMG_H / 2.0],
                  [0.0, 0.0, 1.0]], dtype=np.float32)
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :4] = Rt_yaml
    c2w = np.linalg.inv(w2c)
    c2w[:3, 1] *= -1.0
    c2w[:3, 2] *= -1.0
    return K, c2w.astype(np.float32)


def _decode_sailvos_depth(depth_raw, P_inv):
    """Decode SAIL-VOS NDC z-buffer to metric camera-space depth."""
    H, W = depth_raw.shape
    no_z_mask = depth_raw == _SKY_SENTINEL
    depth_scaled = depth_raw.astype(np.float32) / _DEPTH_SCALE - _DEPTH_OFFSET
    px = np.arange(W, dtype=np.float32)
    py = np.arange(H, dtype=np.float32)
    pxg, pyg = np.meshgrid(px, py, sparse=False)
    ndc_x = (2.0 / (W - 1)) * pxg - 1.0
    ndc_y = (-2.0 / (H - 1)) * pyg + 1.0
    ones = np.ones_like(depth_scaled)
    ndc = np.stack([ndc_x, ndc_y, depth_scaled, ones], axis=-1).reshape(-1, 4)
    cam = ndc @ P_inv.astype(np.float32)
    w = cam[:, 3:4]
    safe = np.abs(w) > 1e-9
    cam = np.divide(cam, w, out=np.zeros_like(cam), where=safe)
    metric = (-cam[:, 2]).reshape(H, W)
    metric = np.where(np.isfinite(metric), metric, 0.0).astype(np.float32)
    metric[metric < 0] = 0.0
    metric[no_z_mask] = 0.0
    return metric, no_z_mask


def _resolve_modality_root(root, split, modality):
    """Locate the directory directly containing per-scene folders."""
    base = osp.join(root, f"sailvos3d_{split}_{modality}")
    nested = osp.join(base, f"sailvos3d_{split}_{modality}")
    for cand in (base, nested):
        if not osp.isdir(cand):
            continue
        try:
            entries = [e for e in os.listdir(cand) if osp.isdir(osp.join(cand, e))]
        except OSError:
            continue
        if len(entries) == 1 and entries[0] == f"sailvos3d_{split}_{modality}":
            continue
        if entries:
            return cand
    raise FileNotFoundError(f"[SAIL-VOS] Cannot locate '{modality}' for '{split}' under {root}")

from wm_common.data.image import imread_cv2

DATASET_NAME = "sailvos"


def _mod_root(src_root, split):
    return {m: _resolve_modality_root(src_root, split, m) for m in _MOD_INNER}


def _scene_dir(mod_root, scene, modality):
    sub, _ = _MOD_INNER[modality]
    return osp.join(mod_root[modality], scene, sub)


def _frame_path(mod_root, scene, basename, modality):
    sub, ext = _MOD_INNER[modality]
    return osp.join(mod_root[modality], scene, sub, basename + ext)


def _basename_intersection(mod_root, scene):
    """Basenames present in ALL of rgb/depth/camera/rage (mirrors source)."""
    try:
        rgb = {f[:-4] for f in os.listdir(_scene_dir(mod_root, scene, "images")) if f.endswith(".bmp")}
        dpt = {f[:-4] for f in os.listdir(_scene_dir(mod_root, scene, "depth")) if f.endswith(".npy")}
        cam = {f[:-5] for f in os.listdir(_scene_dir(mod_root, scene, "camera")) if f.endswith(".yaml")}
        rge = {f[:-4] for f in os.listdir(_scene_dir(mod_root, scene, "rage_matrices")) if f.endswith(".npz")}
    except (FileNotFoundError, NotADirectoryError):
        return []
    return sorted(rgb & dpt & cam & rge)


def read_split(src_root, split):
    p = osp.join(src_root, "split", f"split_{split}.txt")
    with open(p) as f:
        return [ln.strip() for ln in f if ln.strip()]


def pack_scene(src_root, split, scene, out_h5, overwrite=False):
    """Pack one (split, scene) into out_h5. Returns 'ok'|'skip'|'empty'|'error'."""
    mod_root = _mod_root(src_root, split)
    basenames = _basename_intersection(mod_root, scene)
    if not basenames:
        return "empty"

    N0 = len(basenames)
    if h5_common.should_skip(out_h5, N0, require_normal=True) and not overwrite:
        print(f"[sailvos] skip existing (N={N0}): {out_h5}")
        return "skip"

    rgb_list, depth_list, K_list, P_list, normal_list, frame_names = [], [], [], [], [], []
    for bn in basenames:
        rgb = imread_cv2(_frame_path(mod_root, scene, bn, "images"))  # RGB
        if rgb is None:
            continue
        try:
            depth_raw = np.load(_frame_path(mod_root, scene, bn, "depth")).astype(np.float32)
            P_inv = np.load(_frame_path(mod_root, scene, bn, "rage_matrices"))["P_inv"].astype(np.float32)
            K_yaml, Rt_yaml = _parse_camera_yaml(_frame_path(mod_root, scene, bn, "camera"))
        except Exception:
            continue
        depthmap, _ = _decode_sailvos_depth(depth_raw, P_inv)
        depthmap = np.nan_to_num(depthmap, nan=0.0, posinf=0.0, neginf=0.0)
        K, c2w = _yaml_camera_to_opencv(K_yaml, Rt_yaml)
        if not np.isfinite(c2w).all():
            continue

        # Precompute GT normal (framework Depth2Normal on cleaned float32 depth+K)
        normal = h5_common.compute_normal_native(depthmap, K)

        rgb_list.append(rgb)
        depth_list.append(depthmap)
        K_list.append(K)
        P_list.append(c2w)
        normal_list.append(normal)
        frame_names.append(bn)

    if not rgb_list:
        return "empty"

    h5_common.write_scene_h5(
        out_h5,
        rgb_list, depth_list, K_list, P_list,
        DATASET_NAME,
        normal_list=normal_list,
        normal_source="depth2normal",
        frame_names=frame_names,
        extra_attrs={"is_metric": True, "scene": scene, "split": split},
        fs="posix",
    )
    print(f"[sailvos] wrote {out_h5}  (N={len(rgb_list)})")
    return "ok"


def _worker(src_root, split, scene, out_root, overwrite):
    try:
        out_h5 = osp.join(out_root, split, scene + ".h5")
        status = pack_scene(src_root, split, scene, out_h5, overwrite=overwrite)
        return (f"{split}/{scene}", status, None)
    except Exception as e:
        return (f"{split}/{scene}", "error",
                f"{type(e).__name__}: {e}\n{traceback.format_exc()}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Pack SAIL-VOS 3D into per-scene H5.")
    ap.add_argument("--src_root", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--scenes", default=None, help="Comma-separated scene names.")
    ap.add_argument("--limit_scenes", type=int, default=None)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--shard", default=None, help="i/N strided shard.")
    args = ap.parse_args(argv)

    scenes = ([s.strip() for s in args.scenes.split(",")]
              if args.scenes else read_split(args.src_root, args.split))
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        scenes = scenes[i::n]
    if args.limit_scenes:
        scenes = scenes[: args.limit_scenes]
    print(f"[sailvos] split={args.split} {len(scenes)} scenes -> {args.out_root}", flush=True)

    os.makedirs(osp.join(args.out_root, args.split), exist_ok=True)
    t0 = time.time()
    ok = skip = err = empty = 0
    with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
        futs = {pool.submit(_worker, args.src_root, args.split, s, args.out_root, args.overwrite): s
                for s in scenes}
        for n, fut in enumerate(as_completed(futs), 1):
            tag, status, msg = fut.result()
            ok += status == "ok"; skip += status == "skip"
            empty += status == "empty"; err += status == "error"
            if status == "error":
                print(f"[sailvos][ERROR] {tag}\n{msg}", flush=True)
            if n % 10 == 0 or n == len(scenes):
                el = time.time() - t0
                print(f"[sailvos] {n}/{len(scenes)} ok={ok} skip={skip} empty={empty} "
                      f"err={err} {n/max(el,1):.2f} scene/s", flush=True)
    print(f"[sailvos] DONE ok={ok} skip={skip} empty={empty} err={err} total={len(scenes)}")


if __name__ == "__main__":
    main()
