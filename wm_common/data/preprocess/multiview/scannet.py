#!/usr/bin/env python3
# --------------------------------------------------------
# Pack ScanNet (v1) into per-scene HDF5 files (one split at a time).
#
# Input: a prepared ScanNet tree, not the original .sens files.
# {ROOT}/scans_train|scans_test/{scene}/{color,depth,cam,moge_normal}/. Frame
# list comes from {scene}/new_scene_metadata.npz["images"]. We pack into
# {out_root}/{scene}.h5 for the chosen split.
#
# Per-frame data, indexed by basename without a file extension:
#   rgb    = imread_cv2("color/{base}.jpg")
#   depth  = imread_cv2("depth/{base}.png", UNCHANGED) / 1000 ; nan_to_num    # metres
#   normal = np.load("moge_normal/{base}.npy")      # MoGe normal, H x W x 3
#   cam    = np.load("cam/{base}.npz") -> pose (c2w), intrinsics
# --------------------------------------------------------
import argparse
import os
import os.path as osp
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np


from . import h5_common
from wm_common.data.image import imread_cv2

DATASET_NAME = "ScanNet"


def discover_scenes(root: str, split: str):
    scene_root = osp.join(root, "scans_train" if split == "train" else "scans_test")
    scenes = sorted(
        s for s in os.listdir(scene_root)
        if s.startswith("scene") and osp.isdir(osp.join(scene_root, s))
    )
    return scene_root, [(s, osp.join(scene_root, s)) for s in scenes]


def pack_scene(scene, scene_dir, out_h5, fs="posix", overwrite=False):
    meta_path = osp.join(scene_dir, "new_scene_metadata.npz")
    if not osp.exists(meta_path):
        return "empty"
    with np.load(meta_path, allow_pickle=True) as data:
        # Some prepared splits store names as fixed-width NumPy byte strings.
        basenames = [os.fsdecode(b) if isinstance(b, bytes) else str(b) for b in data["images"]]
    N = len(basenames)
    if N == 0:
        return "empty"
    if not overwrite and h5_common.should_skip(out_h5, N):
        return "skip"

    rgb_dir = osp.join(scene_dir, "color")
    depth_dir = osp.join(scene_dir, "depth")
    cam_dir = osp.join(scene_dir, "cam")
    normal_dir = osp.join(scene_dir, "moge_normal")

    rgb_list, depth_list, K_list, P_list, normal_list = [], [], [], [], []
    for base in basenames:
        image = imread_cv2(osp.join(rgb_dir, base + ".jpg"))
        depth = imread_cv2(osp.join(depth_dir, base + ".png"), cv2.IMREAD_UNCHANGED)
        depth = depth.astype(np.float32) / 1000.0
        depth = np.nan_to_num(depth, nan=0, posinf=0, neginf=0)
        normal = np.load(osp.join(normal_dir, base + ".npy")).astype(np.float32)
        with np.load(osp.join(cam_dir, base + ".npz")) as cam:
            K = cam["intrinsics"].astype(np.float32)
            P = cam["pose"].astype(np.float32)

        rgb_list.append(image); depth_list.append(depth)
        K_list.append(K); P_list.append(P); normal_list.append(normal)

    h5_common.write_scene_h5(
        out_h5, rgb_list, depth_list, K_list, P_list, DATASET_NAME,
        normal_list=normal_list, normal_source="moge",
        frame_names=basenames, extra_attrs={"scene_rel": scene}, fs=fs,
    )
    return "ok"


def _worker(scene, scene_dir, out_root, fs, overwrite):
    try:
        out_h5 = Path(out_root) / (scene + ".h5")
        return (scene, pack_scene(scene, scene_dir, str(out_h5), fs, overwrite), None)
    except Exception as e:
        return (scene, "error", f"{type(e).__name__}: {e}\n{traceback.format_exc()}")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Pack one prepared ScanNet split into per-scene H5 files.",
        epilog="Each scene needs new_scene_metadata.npz (images), color/*.jpg, "
               "depth/*.png (mm), cam/*.npz (pose, intrinsics) and moge_normal/*.npy.",
    )
    ap.add_argument("--src_root", required=True, help="Parent of scans_train/ or scans_test/.")
    ap.add_argument("--out_root", required=True, help="Output directory for this split.")
    ap.add_argument("--split", default="train", choices=["train", "test"])
    ap.add_argument("--num_workers", type=int, default=1,
                    help="Parallel scenes (default: 1; each worker holds an entire scene in RAM).")
    ap.add_argument("--limit_scenes", type=int, default=None)
    ap.add_argument("--shard", default=None, help="i/N strided shard across N jobs (0-indexed i)")
    ap.add_argument("--fs", choices=["posix", "inplace"], default="posix",
                    help="Atomic rename (default) or direct writes without rename.")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    scene_root, scenes = discover_scenes(args.src_root, args.split)
    print(f"[ScanNet] discovered {len(scenes)} scenes under {scene_root}", flush=True)
    if args.limit_scenes:
        scenes = scenes[: args.limit_scenes]
        print(f"[ScanNet] limit_scenes -> packing {len(scenes)}", flush=True)
    if args.shard:
        _i,_n = (int(x) for x in args.shard.split("/"))
        scenes = scenes[_i::_n]
        print(f"[shard {args.shard}] -> {len(scenes)} items", flush=True)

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
            print(f"[ScanNet] {s}: {status}", flush=True)
    print(f"[ScanNet] DONE in {(time.time()-t0):.1f}s  ok={ok} skip={skip} "
          f"empty={empty} err={err} total={len(scenes)}", flush=True)
    if err:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
