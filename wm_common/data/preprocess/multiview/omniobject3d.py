#!/usr/bin/env python3
# --------------------------------------------------------
# Pack OmniObject3D into per-scene HDF5 files.
#
# ONE H5 per object scene == ONE MultiViewDataset scene, mirroring
# OmniObject3D_Multi (Pattern A with a
# (scene, id) start_img_ids tuple list; pose_sort=True is enabled by the viewer).
#
# Per-frame source read (omniobject3d.py L286-297):
#   rgb   = imread_cv2("rgb/{base}.png")
#   depth = np.load("depth/{base}.npy"); depth[depth>10]=-1; nan_to_num   # sky=-1
#   cam   = np.load("cam/{base}.npz") -> pose (c2w), intrinsics
# is_metric=False. We store the >10->-1 (sky) depth; the pose_sort MST in the
# loader re-derives its >10->0 variant from the stored depth (sky -1 -> 0).
#
# Frame ordering uses extract_number (numeric sort of basenames) to match source.
# --------------------------------------------------------
import argparse
import os
import os.path as osp
import re
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np


from . import h5_common
from wm_common.data.image import imread_cv2

DATASET_NAME = "OmniObject3D"


def extract_number(filename):
    m = re.search(r"\d+", filename)
    return int(m.group()) if m else 0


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
    basenames = sorted(
        (f[:-4] for f in os.listdir(rgb_dir) if f.endswith(".png")),
        key=extract_number,
    )
    N = len(basenames)
    if N == 0:
        return "empty"
    if not overwrite and h5_common.should_skip(out_h5, N):
        return "skip"

    rgb_list, depth_list, K_list, P_list, normal_list = [], [], [], [], []
    for base in basenames:
        image = imread_cv2(osp.join(rgb_dir, base + ".png"))
        depth = np.load(osp.join(depth_dir, base + ".npy")).astype(np.float32)
        depth[depth > 10] = -1.0
        depth = np.nan_to_num(depth, nan=0, posinf=0, neginf=0)
        cam = np.load(osp.join(cam_dir, base + ".npz"))
        K = cam["intrinsics"].astype(np.float32)
        P = cam["pose"].astype(np.float32)
        normal = h5_common.compute_normal_native(depth, K)

        rgb_list.append(image); depth_list.append(depth)
        K_list.append(K); P_list.append(P); normal_list.append(normal)

    h5_common.write_scene_h5(
        out_h5, rgb_list, depth_list, K_list, P_list, DATASET_NAME,
        normal_list=normal_list, normal_source="depth2normal",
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
    ap = argparse.ArgumentParser(description="Pack OmniObject3D into per-scene H5.")
    ap.add_argument("--src_root", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--num_workers", type=int, default=32)
    ap.add_argument("--limit_scenes", type=int, default=None)
    ap.add_argument("--shard", default=None, help="i/N strided shard across N jobs (0-indexed i)")
    ap.add_argument("--fs", choices=["posix", "inplace"], default="posix")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    scenes = discover_scenes(args.src_root)
    print(f"[OmniObject3D] discovered {len(scenes)} scenes under {args.src_root}", flush=True)
    if args.limit_scenes:
        scenes = scenes[: args.limit_scenes]
    if args.shard:
        _i,_n = (int(x) for x in args.shard.split("/"))
        scenes = scenes[_i::_n]
        print(f"[shard {args.shard}] -> {len(scenes)} items", flush=True)
        print(f"[OmniObject3D] limit_scenes -> packing {len(scenes)}", flush=True)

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
            print(f"[OmniObject3D] {s}: {status}", flush=True)
    print(f"[OmniObject3D] DONE in {(time.time()-t0):.1f}s  ok={ok} skip={skip} "
          f"empty={empty} err={err} total={len(scenes)}", flush=True)


if __name__ == "__main__":
    main()
