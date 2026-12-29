#!/usr/bin/env python3
# --------------------------------------------------------
# Pack Habitat into per-scene HDF5 files.
#
# Habitat is NOT Pattern-A. Source (Habitat):
#   * scenes = ["{dataset}/{scene}", ...]; __len__ = len(scenes) * num_seq
#   * each scene has up to num_seq sequences (seq_id where {seq_id}_1.jpeg exists,
#     seq_id in range(num_seq)); each sequence has num_frames frames (im_idx
#     1..num_frames). _fetch_views(idx): scene_idx=idx//num_seq,
#     seq_offset=idx%num_seq -> one sequence, then samples num_views of its frames.
#   * per frame: {seq}_{im}.jpeg, {seq}_{im}_depth.exr, {seq}_{im}_camera_params.json
#     (camera_intrinsics, R_cam2world, t_cam2world). depth: imread UNCHANGED +
#     nan_to_num (no clamp). is_metric=True (Habitat-Sim depth is metres).
#
# ONE H5 per scene holds ALL (seq_id, im_idx) frames in (seq, im)-sorted order.
# frame_names = ["{seq}_{im}", ...] let the loader rebuild the (seq,im)->local
# lookup; available_sequences + num_frames are stored in attrs for routing.
#
# Defaults match the viewer (which overrides neither): num_seq=200, num_frames=5.
# --------------------------------------------------------
import argparse
import json
import os
import os.path as osp
import re
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np


from . import h5_common
from wm_common.data.image import imread_cv2

DATASET_NAME = "habitat"
_SEQ1_RE = re.compile(r"^(\d+)_1\.jpeg$")


def discover_scenes(root: str, split: str, num_seq: int, limit_scenes=None):
    """Mirror Habitat._build_metadata: return [(scene_rel, scene_dir, avail_seqs)].

    avail_seqs = sorted seq_ids s<num_seq for which {s}_1.jpeg exists, found by a
    SINGLE os.listdir per scene (parsing "{s}_1.jpeg") -- NOT 200 os.path.exists
    probes, which are pathologically slow on network filesystems. Stops early once limit_scenes
    scenes are collected (pilot fast-path).
    """
    out = []
    for data in sorted(os.listdir(root)):
        if data == "habitat-test-scenes":
            continue
        if data == "hm3d":
            data_path = osp.join(data, "val" if split != "train" else "train")
        else:
            data_path = data
        full = osp.join(root, data_path)
        if not osp.isdir(full):
            continue
        for scene_name in sorted(os.listdir(full)):
            scene_dir = osp.join(full, scene_name)
            if not osp.isdir(scene_dir):
                continue
            avail = sorted(
                s for s in (
                    int(m.group(1)) for m in (
                        _SEQ1_RE.match(f) for f in os.listdir(scene_dir)
                    ) if m
                ) if s < num_seq
            )
            if avail:
                out.append((f"{data_path}/{scene_name}", scene_dir, avail))
                if limit_scenes is not None and len(out) >= limit_scenes:
                    return out
    return out


def pack_scene(scene_rel, scene_dir, avail_seqs, out_h5, num_frames=5,
               fs="posix", overwrite=False):
    # Build the flat (seq, im) frame list in deterministic order. Use a single
    # listdir set (not 3 os.path.exists per frame -- slow on network filesystems) to keep only
    # frames whose rgb+depth+cam all exist (matches the source's per-frame guard).
    present = set(os.listdir(scene_dir))
    frames = [
        (s, im) for s in avail_seqs for im in range(1, num_frames + 1)
        if f"{s}_{im}.jpeg" in present
        and f"{s}_{im}_depth.exr" in present
        and f"{s}_{im}_camera_params.json" in present
    ]
    N = len(frames)
    if N == 0:
        return "empty"
    if not overwrite and h5_common.should_skip(out_h5, N):
        return "skip"

    rgb_list, depth_list, K_list, P_list, normal_list, names = [], [], [], [], [], []
    kept_seqs = sorted(set(s for s, _ in frames))
    for (s, im) in frames:
        base = f"{s}_{im}"
        image = imread_cv2(osp.join(scene_dir, base + ".jpeg"))
        depth = imread_cv2(osp.join(scene_dir, base + "_depth.exr"), cv2.IMREAD_UNCHANGED)
        depth = np.nan_to_num(depth, nan=0, posinf=0, neginf=0).astype(np.float32)
        cam = json.load(open(osp.join(scene_dir, base + "_camera_params.json")))
        K = np.array(cam["camera_intrinsics"], dtype=np.float32)
        P = np.eye(4, dtype=np.float32)
        P[:3, :3] = np.array(cam["R_cam2world"], dtype=np.float32)
        P[:3, 3] = np.array(cam["t_cam2world"], dtype=np.float32)
        normal = h5_common.compute_normal_native(depth, K)

        rgb_list.append(image); depth_list.append(depth)
        K_list.append(K); P_list.append(P); normal_list.append(normal)
        names.append(base)

    h5_common.write_scene_h5(
        out_h5, rgb_list, depth_list, K_list, P_list, DATASET_NAME,
        normal_list=normal_list, normal_source="depth2normal",
        frame_names=names,
        extra_attrs={
            "scene_rel": scene_rel,
            "habitat_num_frames": int(num_frames),
            "available_sequences": json.dumps(kept_seqs),
        },
        fs=fs,
    )
    return "ok"


def _worker(scene_rel, scene_dir, avail, out_root, num_frames, fs, overwrite):
    try:
        out_h5 = Path(out_root) / (scene_rel + ".h5")
        return (scene_rel, pack_scene(scene_rel, scene_dir, avail, str(out_h5),
                                      num_frames, fs, overwrite), None)
    except Exception as e:
        return (scene_rel, "error", f"{type(e).__name__}: {e}\n{traceback.format_exc()}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Pack Habitat into per-scene H5.")
    ap.add_argument("--src_root", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--num_seq", type=int, default=200)
    ap.add_argument("--num_frames", type=int, default=5)
    ap.add_argument("--num_workers", type=int, default=32)
    ap.add_argument("--limit_scenes", type=int, default=None)
    ap.add_argument("--shard", default=None, help="i/N strided shard across N jobs (0-indexed i)")
    ap.add_argument("--fs", choices=["posix", "inplace"], default="posix")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    scenes = discover_scenes(args.src_root, args.split, args.num_seq,
                             limit_scenes=args.limit_scenes)
    print(f"[Habitat] discovered {len(scenes)} scenes under {args.src_root}", flush=True)
    if args.limit_scenes:
        scenes = scenes[: args.limit_scenes]
    if args.shard:
        _i,_n = (int(x) for x in args.shard.split("/"))
        scenes = scenes[_i::_n]
        print(f"[shard {args.shard}] -> {len(scenes)} items", flush=True)
        print(f"[Habitat] limit_scenes -> packing {len(scenes)}", flush=True)

    os.makedirs(args.out_root, exist_ok=True)
    t0 = time.time(); ok = skip = empty = err = 0
    with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
        futs = {pool.submit(_worker, sr, sd, av, args.out_root, args.num_frames,
                            args.fs, args.overwrite): sr for sr, sd, av in scenes}
        for fut in as_completed(futs):
            sr, status, msg = fut.result()
            ok += status == "ok"; skip += status == "skip"
            empty += status == "empty"; err += status == "error"
            if status == "error":
                print(f"[ERROR] {sr}\n{msg}", flush=True)
            print(f"[Habitat] {sr}: {status}", flush=True)
    print(f"[Habitat] DONE in {(time.time()-t0):.1f}s  ok={ok} skip={skip} "
          f"empty={empty} err={err} total={len(scenes)}", flush=True)


if __name__ == "__main__":
    main()
