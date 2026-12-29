#!/usr/bin/env python3
"""Build compact streaming-covis CSR sidecars.

Fast metadata conversion modes:
  mapfree   -- converts existing metadata.pkl reference-neighbour scores.
  scannetpp -- converts new_scene_metadata.npz["pairs"] scores.

Generic H5 mode:
  h5 -- computes depth-consistent scores only for pose-near Top-K candidates.
        Intended for pilot/timing of unordered datasets before a full launch.

Outputs are resumable ``ROOT/covis_matrix/<scene>.npz`` files.
"""
from __future__ import annotations

import argparse
import os
import os.path as osp
import pickle
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

from wm_common.data.streaming_covis import (
    FORMAT_VERSION,
    edges_to_csr,
)


def _atomic_save(path, **arrays):
    os.makedirs(osp.dirname(path), exist_ok=True)
    tmp = path + f".tmp.{os.getpid()}.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _write_graph(path, node_ids, edge_src_ids, edge_dst_ids, scores, **meta):
    node_ids = np.asarray(sorted(set(map(int, node_ids))), dtype=np.int64)
    lookup = {int(v): i for i, v in enumerate(node_ids)}
    best = {}
    for a, b, score in zip(edge_src_ids, edge_dst_ids, scores):
        a, b, score = int(a), int(b), float(score)
        if a not in lookup or b not in lookup or a == b:
            continue
        key = (lookup[a], lookup[b])
        best[key] = max(score, best.get(key, -np.inf))
    src = np.fromiter((x[0] for x in best), dtype=np.int64)
    dst = np.fromiter((x[1] for x in best), dtype=np.int64)
    sc = np.fromiter(best.values(), dtype=np.float32)
    node_ids, indptr, indices, sc = edges_to_csr(
        node_ids, src, dst, sc
    )
    _atomic_save(
        path,
        format_version=np.asarray(FORMAT_VERSION),
        node_ids=node_ids,
        indptr=indptr,
        indices=indices,
        scores=sc,
        **{k: np.asarray(v) for k, v in meta.items()},
    )
    return len(node_ids), len(sc)


def _pack_pair(seq, frame):
    return (int(seq) << 32) | int(frame)


def build_mapfree_one(raw_path, out_path, min_store_score, overwrite):
    if osp.exists(out_path) and not overwrite:
        return "skip", 0, 0
    with open(raw_path, "rb") as f:
        data = pickle.load(f)
    nodes, src, dst, scores = set(), [], [], []
    for ref, neighbours in data.items():
        a = _pack_pair(*ref)
        nodes.add(a)
        for target, score in neighbours:
            score = float(score)
            b = _pack_pair(*target)
            nodes.add(b)
            if np.isfinite(score) and score >= min_store_score:
                src.extend((a, b))
                dst.extend((b, a))
                scores.extend((score, score))
    n, m = _write_graph(
        out_path, nodes, src, dst, scores,
        source=np.asarray("mapfree_metadata.pkl"),
        min_store_score=np.float32(min_store_score),
    )
    return "ok", n, m


def _scannet_scene_offsets(cache_path):
    with h5py.File(cache_path, "r", locking=False) as f:
        scenes = [
            x.decode() if isinstance(x, bytes) else str(x)
            for x in f["scenes"][:]
        ]
        sceneids = f["sceneids"][:].astype(np.int64)
    return {
        scene: np.flatnonzero(sceneids == i).astype(np.int64)
        for i, scene in enumerate(scenes)
    }


def build_scannet_one(
    raw_path, out_path, global_ids, min_store_score, overwrite
):
    if osp.exists(out_path) and not overwrite:
        return "skip", 0, 0
    with np.load(raw_path, allow_pickle=True) as z:
        pairs = np.asarray(z["pairs"])
    src, dst, scores = [], [], []
    for a, b, score in pairs:
        score = float(score)
        if np.isfinite(score) and score >= min_store_score:
            ga, gb = int(global_ids[int(a)]), int(global_ids[int(b)])
            src.extend((ga, gb))
            dst.extend((gb, ga))
            scores.extend((score, score))
    n, m = _write_graph(
        out_path, global_ids, src, dst, scores,
        source=np.asarray("scannetpp_new_scene_metadata_pairs"),
        min_store_score=np.float32(min_store_score),
    )
    return "ok", n, m


def _run_parallel(jobs, worker, workers):
    counts = {"ok": 0, "skip": 0, "error": 0}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(worker, *job): job for job in jobs}
        for i, future in enumerate(as_completed(futures), 1):
            try:
                status, n, m = future.result()
            except Exception as error:
                status = "error"
                print(f"[ERR] {futures[future]}: {error}", flush=True)
            counts[status] += 1
            if i % 25 == 0 or i == len(jobs):
                print(
                    f"{i}/{len(jobs)} {counts} elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )
    return counts, time.time() - t0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("mapfree")
    p.add_argument("--raw-root", required=True)
    p.add_argument("--h5-root", required=True)
    p.add_argument("--min-store-score", type=float, default=0.05)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int)
    p.add_argument("--out-dir")
    p.add_argument("--overwrite", action="store_true")
    p = sub.add_parser("scannetpp")
    p.add_argument("--raw-root", required=True)
    p.add_argument("--h5-root", required=True)
    p.add_argument("--min-store-score", type=float, default=0.1)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int)
    p.add_argument("--out-dir")
    p.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    out_dir = args.out_dir or osp.join(args.h5_root, "covis_matrix")
    if args.mode == "mapfree":
        paths = sorted(
            osp.join(args.raw_root, x, "metadata.pkl")
            for x in os.listdir(args.raw_root)
            if osp.isfile(osp.join(args.raw_root, x, "metadata.pkl"))
        )
        if args.limit:
            paths = paths[:args.limit]
        jobs = [
            (
                path,
                osp.join(
                    out_dir,
                    osp.basename(osp.dirname(path)) + ".npz",
                ),
                args.min_store_score,
                args.overwrite,
            )
            for path in paths
        ]
        _run_parallel(jobs, build_mapfree_one, args.workers)
    else:
        offsets = _scannet_scene_offsets(
            osp.join(args.h5_root, "cached_metadata_scannetpp.h5")
        )
        scenes = sorted(
            scene for scene in offsets
            if osp.isfile(
                osp.join(args.raw_root, scene, "new_scene_metadata.npz")
            )
        )
        if args.limit:
            scenes = scenes[:args.limit]
        jobs = [
            (
                osp.join(args.raw_root, scene, "new_scene_metadata.npz"),
                osp.join(out_dir, scene + ".npz"),
                offsets[scene],
                args.min_store_score,
                args.overwrite,
            )
            for scene in scenes
        ]
        _run_parallel(jobs, build_scannet_one, args.workers)


if __name__ == "__main__":
    main()
