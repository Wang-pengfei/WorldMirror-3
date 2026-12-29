#!/usr/bin/env python3
# --------------------------------------------------------
# Pack Matterport3D (MP3D) into per-scene HDF5 files.
#
# Source: MP3D_Multi (OVERLAP-GRAPH sampling, NOT
# Pattern A). Layout: {ROOT}/{scene}/{rgb,depth,cam,moge_normal}/ + overlap.npy.
# images = list of (scene, local_idx, basename); __len__ = len(images);
# _fetch_views picks co-visible views via per-scene overlap.npy.
#
# Per-frame source read (mp3d.py L244-256), reproduced exactly:
#   rgb    = imread_cv2("rgb/{base}.png")
#   depth  = np.load("depth/{base}.npy"); ~isfinite -> 0      # metres
#   normal = np.load("moge_normal/{base}.npy")    # MoGe GT normal (stored!)
#   cam    = np.load("cam/{base}.npz") -> pose (c2w), intrinsics
# is_metric=True. normal_source="moge". We ALSO store the per-scene overlap.npy
# (as h5 dataset 'overlap') so the loader reproduces the overlap-weighted
# sampling exactly. basenames sorted lexicographically (matches source).
# --------------------------------------------------------
import argparse
import os
import os.path as osp
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np


from . import h5_common
import h5py
import hdf5plugin                              # noqa: F401
from wm_common.data.image import imread_cv2

DATASET_NAME = "mp3d"


def discover_scenes(root: str):
    scenes = sorted(
        d for d in os.listdir(root)
        if osp.isdir(osp.join(root, d)) and osp.isdir(osp.join(root, d, "rgb"))
    )
    return [(s, osp.join(root, s)) for s in scenes]


def pack_scene(scene, scene_dir, out_h5, fs="posix", overwrite=False):
    rgb_dir = osp.join(scene_dir, "rgb")
    depth_dir = osp.join(scene_dir, "depth")
    cam_dir = osp.join(scene_dir, "cam")
    normal_dir = osp.join(scene_dir, "moge_normal")
    overlap_path = osp.join(scene_dir, "overlap.npy")
    basenames = sorted(f[:-4] for f in os.listdir(rgb_dir) if f.endswith(".png"))
    N = len(basenames)
    if N == 0 or not osp.exists(overlap_path):
        return "empty"
    if not overwrite and h5_common.should_skip(out_h5, N):
        return "skip"

    overlap = np.load(overlap_path).astype(np.float32)

    rgb_list, depth_list, K_list, P_list, normal_list = [], [], [], [], []
    for base in basenames:
        image = imread_cv2(osp.join(rgb_dir, base + ".png"), 1)  # IMREAD_COLOR
        depth = np.load(osp.join(depth_dir, base + ".npy")).astype(np.float32)
        depth[~np.isfinite(depth)] = 0.0
        normal = np.load(osp.join(normal_dir, base + ".npy")).astype(np.float32)
        cam = np.load(osp.join(cam_dir, base + ".npz"))
        K = cam["intrinsics"].astype(np.float32)
        P = cam["pose"].astype(np.float32)

        rgb_list.append(image); depth_list.append(depth)
        K_list.append(K); P_list.append(P); normal_list.append(normal)

    # Standard write, then append the overlap matrix as an extra dataset.
    h5_common.write_scene_h5(
        out_h5, rgb_list, depth_list, K_list, P_list, DATASET_NAME,
        normal_list=normal_list, normal_source="moge",
        frame_names=basenames, extra_attrs={"scene_rel": scene}, fs=fs,
    )
    # Re-open to add overlap (write_scene_h5 wrote in the chosen fs mode).
    with h5py.File(str(out_h5), "a") as f:
        if "overlap" in f:
            del f["overlap"]
        f.create_dataset("overlap", data=overlap, compression="lzf", chunks=True)
    return "ok"


def _worker(scene, scene_dir, out_root, fs, overwrite):
    try:
        out_h5 = Path(out_root) / (scene + ".h5")
        return (scene, pack_scene(scene, scene_dir, str(out_h5), fs, overwrite), None)
    except Exception as e:
        return (scene, "error", f"{type(e).__name__}: {e}\n{traceback.format_exc()}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Pack MP3D into per-scene H5 (with overlap matrix).")
    ap.add_argument("--src_root", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--num_workers", type=int, default=32)
    ap.add_argument("--limit_scenes", type=int, default=None)
    ap.add_argument("--shard", default=None, help="i/N strided shard across N jobs (0-indexed i)")
    ap.add_argument("--fs", choices=["posix", "inplace"], default="posix")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    scenes = discover_scenes(args.src_root)
    print(f"[MP3D] discovered {len(scenes)} scenes under {args.src_root}", flush=True)
    if args.limit_scenes:
        scenes = scenes[: args.limit_scenes]
    if args.shard:
        _i,_n = (int(x) for x in args.shard.split("/"))
        scenes = scenes[_i::_n]
        print(f"[shard {args.shard}] -> {len(scenes)} items", flush=True)
        print(f"[MP3D] limit_scenes -> packing {len(scenes)}", flush=True)

    os.makedirs(args.out_root, exist_ok=True)
    t0 = time.time(); ok = skip = empty = err = 0
    with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
        futs = {pool.submit(_worker, s, sd, args.out_root, args.fs, args.overwrite): s
                for s, sd in scenes}
        for fut in as_completed(futs):
            s, status, msg = fut.result()
            ok += status == "ok"; skip += status == "skip"
            empty += status == "empty"; err += status == "error"
            if status == "error":
                print(f"[ERROR] {s}\n{msg}", flush=True)
            print(f"[MP3D] {s}: {status}", flush=True)
    print(f"[MP3D] DONE in {(time.time()-t0):.1f}s  ok={ok} skip={skip} "
          f"empty={empty} err={err} total={len(scenes)}", flush=True)


if __name__ == "__main__":
    main()
