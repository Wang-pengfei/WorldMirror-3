#!/usr/bin/env python3
# --------------------------------------------------------
# Pack MegaDepth (highres) into per-(scene,subscene) HDF5 files (variable res).
#
# ONE H5 per "{scene}/{subscene}" sequence, mirroring
# worldmirror3.datasets.loaders._base.megadepth.MegaDepth_Multi. MegaDepth uses a PRE-SAMPLED set
# pool (megadepth_sets_{num_views}.npz / _64.npz): each row is
# [scene_id, img_idx*num_views] with NO rng in _fetch_views. The H5 loader
# SUBCLASSES the source so _load_data reads the SAME sets npz (copied into the H5
# root) -> view selection is identical. Only per-frame reads come from H5.
#
# Per-frame source read (megadepth.py L180-203):
#   img   = all_images[idx]              # basename INCLUDING ".jpg"
#   rgb   = imread_cv2("{img}.jpg")      # i.e. file is "{img}.jpg" on disk
#   depth = imread_cv2("{img}.exr")      # float32; edge_mask(rtol=0.01)->0
#   cam   = np.load("{img}.npz")         # intrinsics, cam2world
#   normal= np.load("moge_normal/{img}.npy")   # [H,W,3] in [-1,1]
# is_metric=False (MegaDepth SfM scale is arbitrary). normal_source="moge"; NO
# moge_depth. We pack EVERY frame on disk for the scene (keyed by img name), so
# any set index into all_images resolves.
# --------------------------------------------------------
import argparse
import os
import os.path as osp
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from wm_common.utils.depth import depth_edge


from . import h5_common
from wm_common.data.image import imread_cv2

DATASET_NAME = "MegaDepth"
EDGE_MASK_RTOL = 0.01


def discover_sequences(root):
    """Return [(scene, subscene)] from the sets cache's scene list (source order)."""
    base = osp.join(root, "megadepth_sets_64.npz")
    with np.load(base, allow_pickle=True) as data:
        scenes = data["scenes"]
    out = []
    for s in scenes:
        scene, subscene = str(s).split()
        out.append((scene, subscene))
    return out


def pack_sequence(root, scene, subscene, out_h5, fs="posix", overwrite=False):
    seq_dir = osp.join(root, scene, subscene)
    if not osp.isdir(seq_dir):
        return "empty"
    # frames on disk: "{img}.jpg" where img already ends in ".jpg" -> "*.jpg.jpg"
    # Only keep frames that have a moge_normal (the set pool only references those;
    # some disk frames lack moge_normal and are never sampled).
    imgs = sorted(f[:-4] for f in os.listdir(seq_dir) if f.endswith(".jpg"))
    imgs = [im for im in imgs
            if osp.exists(osp.join(seq_dir, "moge_normal", im + ".npy"))]
    N = len(imgs)
    if N == 0:
        return "empty"
    if not overwrite and h5_common.should_skip(out_h5, N):
        return "skip"

    rgb_list, depth_list, K_list, P_list, normal_list, names = [], [], [], [], [], []
    for img in imgs:
        rgb = imread_cv2(osp.join(seq_dir, img + ".jpg"))                         # RGB
        depth = imread_cv2(osp.join(seq_dir, img + ".exr")).astype(np.float32)
        edge_mask = depth_edge(depth, rtol=EDGE_MASK_RTOL)
        depth[edge_mask] = 0.0
        depth = np.nan_to_num(depth, nan=0, posinf=0, neginf=0)
        cam = np.load(osp.join(seq_dir, img + ".npz"))
        K = np.float32(cam["intrinsics"])
        P = np.float32(cam["cam2world"])
        normal = np.load(osp.join(seq_dir, "moge_normal", img + ".npy")).astype(np.float32)

        rgb_list.append(rgb); depth_list.append(depth)
        K_list.append(K); P_list.append(P); normal_list.append(normal); names.append(img)

    h5_common.write_scene_h5_vlen(
        out_h5, rgb_list, depth_list, K_list, P_list, DATASET_NAME,
        normal_list=normal_list, normal_source="moge",
        frame_names=names, extra_attrs={"scene_rel": f"{scene}/{subscene}"}, fs=fs,
    )
    return "ok"


def _worker(root, scene, subscene, out_root, fs, overwrite):
    rel = f"{scene}/{subscene}"
    try:
        out_h5 = Path(out_root) / (rel + ".h5")
        return (rel, pack_sequence(root, scene, subscene, str(out_h5), fs, overwrite), None)
    except Exception as e:
        return (rel, "error", f"{type(e).__name__}: {e}\n{traceback.format_exc()}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Pack MegaDepth into per-sequence vlen H5.")
    ap.add_argument("--src_root", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--num_workers", type=int, default=32)
    ap.add_argument("--limit_scenes", type=int, default=None)
    ap.add_argument("--shard", default=None, help="i/N strided shard across N jobs (0-indexed i)")
    ap.add_argument("--fs", choices=["posix", "inplace"], default="posix")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    seqs = discover_sequences(args.src_root)
    print(f"[MegaDepth] discovered {len(seqs)} sequences", flush=True)
    if args.limit_scenes:
        seqs = seqs[: args.limit_scenes]
    if args.shard:
        _i,_n = (int(x) for x in args.shard.split("/"))
        seqs = seqs[_i::_n]
        print(f"[shard {args.shard}] -> {len(seqs)} items", flush=True)
        print(f"[MegaDepth] limit_scenes -> packing {len(seqs)}", flush=True)

    os.makedirs(args.out_root, exist_ok=True)
    # Copy the sets caches so the H5 loader's _load_data finds them in out_root.
    import shutil
    for f in os.listdir(args.src_root):
        if f.startswith("megadepth_sets_") and f.endswith(".npz"):
            dst = osp.join(args.out_root, f)
            if not osp.exists(dst):
                try:
                    shutil.copy2(osp.join(args.src_root, f), dst)
                    print(f"[MegaDepth] copied {f} -> out_root", flush=True)
                except Exception as e:
                    print(f"[MegaDepth] WARN copy {f}: {e}", flush=True)

    t0 = time.time(); ok = skip = empty = err = 0
    with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
        futs = {pool.submit(_worker, args.src_root, sc, sub, args.out_root, args.fs, args.overwrite): f"{sc}/{sub}"
                for sc, sub in seqs}
        for fut in as_completed(futs):
            rel, status, msg = fut.result()
            ok += status == "ok"; skip += status == "skip"
            empty += status == "empty"; err += status == "error"
            if status == "error":
                print(f"[ERROR] {rel}\n{msg}", flush=True)
            print(f"[MegaDepth] {rel}: {status}", flush=True)
    print(f"[MegaDepth] DONE in {(time.time()-t0):.1f}s  ok={ok} skip={skip} "
          f"empty={empty} err={err} total={len(seqs)}", flush=True)


if __name__ == "__main__":
    main()
