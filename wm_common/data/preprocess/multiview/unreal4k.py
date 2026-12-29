#!/usr/bin/env python3
# --------------------------------------------------------
# Pack UnReal4K into per-(scene,mode) HDF5 files.
#
# Source layout: {ROOT}/{scene}/{mode}/ with mode in {"0","1"}; each holds
# {base}_rgb.png, {base}_depth.npy, {base}.npz (intrinsics, cam2world). ONE H5
# per "{scene}/{mode}" == ONE MultiViewDataset scene, mirroring
# UnReal4K_Multi (Pattern A, __len__ x10).
#
# Per-frame source read (unreal4k.py L155-167), reproduced exactly:
#   rgb   = imread_cv2("{base}_rgb.png")
#   depth = np.load("{base}_depth.npy"); depth[depth>=1000]=-1; nan_to_num
#   cam   = np.load("{base}.npz") -> intrinsics, cam2world
#   camera_pose = R_conv @ cam2world          # UE -> OpenCV (stored CONVERTED)
# is_metric=True. We store the R_conv-converted c2w so the loader reads it back
# directly (no re-conversion).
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
from wm_common.data.image import imread_cv2

DATASET_NAME = "UnReal4K"
R_CONV = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                  dtype=np.float32)  # UE -> OpenCV (matches unreal4k.py L15-17)


def discover_units(root: str):
    """[(scene_rel, abs_dir)] where scene_rel = '{scene}/{mode}', mode in 0/1.
    Mirrors source seq_dirs = sorted([ROOT/scene/mode ...])."""
    scene_dirs = sorted(
        d for d in os.listdir(root) if osp.isdir(osp.join(root, d))
    )
    seq = sorted(
        osp.join(root, scene, mode)
        for scene in scene_dirs for mode in ["0", "1"]
        if osp.isdir(osp.join(root, scene, mode))
    )
    out = []
    for seq_dir in seq:
        rel = "/".join(seq_dir.rstrip("/").split("/")[-2:])  # scene/mode
        out.append((rel, seq_dir))
    return out


def pack_unit(scene_rel, seq_dir, out_h5, fs="posix", overwrite=False):
    basenames = sorted(f[:-8] for f in os.listdir(seq_dir) if f.endswith("_rgb.png"))
    N = len(basenames)
    if N == 0:
        return "empty"
    if not overwrite and h5_common.should_skip(out_h5, N):
        return "skip"

    rgb_list, depth_list, K_list, P_list, normal_list = [], [], [], [], []
    for base in basenames:
        image = imread_cv2(osp.join(seq_dir, base + "_rgb.png"))
        depth = np.load(osp.join(seq_dir, base + "_depth.npy")).astype(np.float32)
        depth[depth >= 1000] = -1.0
        depth = np.nan_to_num(depth, nan=0, posinf=0, neginf=0)
        cam = np.load(osp.join(seq_dir, base + ".npz"))
        K = cam["intrinsics"].astype(np.float32)
        P = (R_CONV @ cam["cam2world"].astype(np.float32)).astype(np.float32)
        normal = h5_common.compute_normal_native(depth, K)

        rgb_list.append(image); depth_list.append(depth)
        K_list.append(K); P_list.append(P); normal_list.append(normal)

    h5_common.write_scene_h5(
        out_h5, rgb_list, depth_list, K_list, P_list, DATASET_NAME,
        normal_list=normal_list, normal_source="depth2normal",
        frame_names=basenames, extra_attrs={"scene_rel": scene_rel}, fs=fs,
    )
    return "ok"


def _worker(scene_rel, seq_dir, out_root, fs, overwrite):
    try:
        out_h5 = Path(out_root) / (scene_rel + ".h5")
        return (scene_rel, pack_unit(scene_rel, seq_dir, str(out_h5), fs, overwrite), None)
    except Exception as e:
        return (scene_rel, "error", f"{type(e).__name__}: {e}\n{traceback.format_exc()}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Pack UnReal4K into per-(scene,mode) H5.")
    ap.add_argument("--src_root", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--num_workers", type=int, default=32)
    ap.add_argument("--limit_scenes", type=int, default=None)
    ap.add_argument("--shard", default=None, help="i/N strided shard across N jobs (0-indexed i)")
    ap.add_argument("--fs", choices=["posix", "inplace"], default="posix")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    units = discover_units(args.src_root)
    print(f"[UnReal4K] discovered {len(units)} (scene,mode) units under {args.src_root}", flush=True)
    if args.limit_scenes:
        units = units[: args.limit_scenes]
    if args.shard:
        _i,_n = (int(x) for x in args.shard.split("/"))
        units = units[_i::_n]
        print(f"[shard {args.shard}] -> {len(units)} items", flush=True)
        print(f"[UnReal4K] limit_scenes -> packing {len(units)}", flush=True)

    os.makedirs(args.out_root, exist_ok=True)
    t0 = time.time(); ok = skip = empty = err = 0
    with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
        futs = {pool.submit(_worker, sr, sd, args.out_root, args.fs, args.overwrite): sr
                for sr, sd in units}
        for fut in as_completed(futs):
            sr, status, msg = fut.result()
            ok += status == "ok"; skip += status == "skip"
            empty += status == "empty"; err += status == "error"
            if status == "error":
                print(f"[ERROR] {sr}\n{msg}", flush=True)
            print(f"[UnReal4K] {sr}: {status}", flush=True)
    print(f"[UnReal4K] DONE in {(time.time()-t0):.1f}s  ok={ok} skip={skip} "
          f"empty={empty} err={err} total={len(units)}", flush=True)


if __name__ == "__main__":
    main()
