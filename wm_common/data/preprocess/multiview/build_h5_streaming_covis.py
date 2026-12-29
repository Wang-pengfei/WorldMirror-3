#!/usr/bin/env python3
"""Build depth-consistent Top-K streaming-covis graphs for H5 scenes.

This is the generic pilot/full builder for unordered H5 datasets. It is
resumable and writes one sidecar per source H5 under ``ROOT/covis_matrix``.
Candidate pairs are pruned by camera-centre Top-K before exact bidirectional
depth reprojection, reducing O(N²) exact comparisons to O(N*K).
"""
from __future__ import annotations

import argparse
import os
import os.path as osp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

from wm_common.data.storage.frames import read_frame
from wm_common.data.streaming_covis import (
    FORMAT_VERSION,
    edges_to_csr,
)
from .covisibility import (
    _backproject,
    _covis_directed,
)


def _read_depth(f, i):
    if "depth" in f:
        try:
            _rgb, depth, _normal = read_frame(f, i)
            return depth.astype(np.float32)
        except Exception:
            return f["depth"][i].astype(np.float32)
    flat_name = (
        "depth_flat" if "depth_flat" in f else "depth_clean_flat"
    )
    h, w = map(int, f["depth_shape"][i])
    return np.asarray(f[flat_name][i]).reshape(h, w).astype(np.float32)


def _thumbnail(depth, K, stride):
    depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
    depth[depth < 0] = 0
    thumb = depth[::stride, ::stride].copy()
    Kt = np.asarray(K, dtype=np.float64).copy()
    Kt[0] /= stride
    Kt[1] /= stride
    return thumb, Kt


def _candidate_pairs(centers, topk):
    n = len(centers)
    pairs = set()
    block = 512
    for lo in range(0, n, block):
        d2 = np.sum(
            (centers[lo:lo + block, None] - centers[None]) ** 2,
            axis=2,
        )
        for bi in range(d2.shape[0]):
            i = lo + bi
            k = min(n, int(topk) + 1)
            ids = np.argpartition(d2[bi], k - 1)[:k]
            for j in ids:
                j = int(j)
                if i != j:
                    pairs.add((min(i, j), max(i, j)))
    return sorted(pairs)


def _output_path(root, source):
    rel = osp.relpath(source, root)
    return osp.join(root, "covis_matrix", osp.splitext(rel)[0] + ".npz")


def _effective_topk(n, requested):
    if requested > 0:
        return min(n - 1, int(requested))
    if n <= 100:
        return min(n - 1, 64)
    if n < 256:
        return min(n - 1, 96)
    return min(n - 1, 128)


def build_one(path, root, topk, stride, rel_tol, min_score, overwrite):
    out = _output_path(root, path)
    if osp.exists(out) and not overwrite:
        return path, "skip", 0, 0, 0.0
    t0 = time.time()
    with h5py.File(path, "r", locking=False) as f:
        poses = f["poses"][:].astype(np.float64)
        Ks = f["intrinsics"][:].astype(np.float64)
        n = len(poses)
        effective_topk = _effective_topk(n, topk)
        depths, Kthumbs, world_pts = [], [], []
        for i in range(n):
            d, kt = _thumbnail(_read_depth(f, i), Ks[i], stride)
            pc, _ = _backproject(d, kt, 1)
            pw = (
                pc @ poses[i, :3, :3].T + poses[i, :3, 3][None]
                if len(pc) else pc
            )
            depths.append(d)
            Kthumbs.append(kt)
            world_pts.append(pw)
    pairs = _candidate_pairs(poses[:, :3, 3], effective_topk)
    src, dst, scores = [], [], []
    for i, j in pairs:
        ab = _covis_directed(
            world_pts[i], Kthumbs[j], poses[j], depths[j], rel_tol
        )
        ba = _covis_directed(
            world_pts[j], Kthumbs[i], poses[i], depths[i], rel_tol
        )
        score = float(np.sqrt(max(ab, 0.0) * max(ba, 0.0)))
        if score >= min_score:
            src.extend((i, j))
            dst.extend((j, i))
            scores.extend((score, score))
    node_ids, indptr, indices, scores = edges_to_csr(
        np.arange(n, dtype=np.int64), src, dst, scores
    )
    os.makedirs(osp.dirname(out), exist_ok=True)
    tmp = out + f".tmp.{os.getpid()}.npz"
    np.savez_compressed(
        tmp,
        format_version=np.asarray(FORMAT_VERSION),
        node_ids=node_ids,
        indptr=indptr,
        indices=indices,
        scores=scores,
        source_h5=np.asarray(osp.relpath(path, root)),
        topk=np.int32(effective_topk),
        stride=np.int32(stride),
        rel_tol=np.float32(rel_tol),
        min_store_score=np.float32(min_score),
    )
    os.replace(tmp, out)
    return path, "ok", n, len(scores), time.time() - t0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--pattern", default="**/*.h5")
    ap.add_argument("--include-suffix", help="e.g. _random.h5")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int)
    ap.add_argument(
        "--topk", type=int, default=0,
        help="0=adaptive: <=100 ->64, <256 ->96, otherwise 128",
    )
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--rel-tol", type=float, default=0.1)
    ap.add_argument("--min-score", type=float, default=0.1)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    import glob
    paths = sorted(
        p for p in glob.glob(osp.join(args.root, args.pattern), recursive=True)
        if not osp.basename(p).startswith("cached_metadata")
        and "covis_matrix" not in p.split(os.sep)
        and (
            not args.include_suffix
            or p.endswith(args.include_suffix)
        )
    )
    if args.limit:
        paths = paths[:args.limit]
    t0 = time.time()
    counts = {"ok": 0, "skip": 0, "error": 0}
    durations = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                build_one, p, args.root, args.topk, args.stride,
                args.rel_tol, args.min_score, args.overwrite,
            ): p for p in paths
        }
        for i, future in enumerate(as_completed(futures), 1):
            try:
                _p, status, n, m, sec = future.result()
                counts[status] += 1
                if status == "ok":
                    durations.append(sec)
            except Exception as error:
                counts["error"] += 1
                print(f"[ERR] {futures[future]}: {error}", flush=True)
            if i % 10 == 0 or i == len(paths):
                med = float(np.median(durations)) if durations else 0.0
                eta = med * max(0, len(paths) - i) / max(1, args.workers)
                print(
                    f"{i}/{len(paths)} {counts} median={med:.1f}s "
                    f"ETA={eta/3600:.2f}h elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
