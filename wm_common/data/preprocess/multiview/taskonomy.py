#!/usr/bin/env python3
# --------------------------------------------------------
# Re-pack Taskonomy per-building H5: replace the stored GT `normal` (float16)
# with the MoGe normal from source .npy, uint8-encoded. Everything else
# (rgb/depth_clean/intrinsics/poses/point_ids/view_ids) is copied VERBATIM.
#
# Source MoGe path: {SRC}/{building}_moge_normal/moge_normal/
#                   point_{p}_view_{v}_domain_moge_normal.npy   (float32 [H,W,3], unit)
# Matched to each H5 frame by (point_ids[i], view_ids[i]).
#
# Output: `normal` dataset becomes uint8 [N,H,W,3]; attrs has_moge_normal=True,
# has_gt_normal=False, normal_source="moge", normal_encoding="uint8".
# The H5 loader reads `normal` (dtype-aware decode) and passes normalmap=...,
# gated on normal_enhancement (taskonomy IS a moge/real dataset).
#
# Usage: python -m wm_common.datasets multiview taskonomy --h5_root data/taskonomy_h5 \
#          --src_root data/Taskonomy --out_root data/taskonomy_moge [--buildings b1,b2]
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

import hdf5plugin  # noqa: F401
import h5py
import numpy as np

COMPRESSION = hdf5plugin.Blosc2(cname="zstd", clevel=3)


def encode_normal_u8(n_f32):
    n = np.nan_to_num(n_f32.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    n = np.clip(n, -1.0, 1.0)
    return np.round((n * 0.5 + 0.5) * 255.0).clip(0, 255).astype(np.uint8)


def moge_npy_path(src_root, building, p, v):
    return osp.join(src_root, f"{building}_moge_normal", "moge_normal",
                    f"point_{p}_view_{v}_domain_moge_normal.npy")


def repack_building(src_h5, building, src_root, dst_h5, overwrite=False):
    """Graft MoGe normal onto one building's H5. Returns status str."""
    if osp.exists(dst_h5) and not overwrite:
        try:
            with h5py.File(dst_h5, "r", locking=False) as f:
                if f.attrs.get("normal_source") == "moge" and f.attrs.get("normal_encoding") == "uint8":
                    print(f"[taskonomy] skip (already moge-uint8): {dst_h5}")
                    return "skip"
        except Exception:
            pass

    tmp = dst_h5 + f".tmp.{os.getpid()}"
    os.makedirs(osp.dirname(dst_h5), exist_ok=True)
    miss = 0
    try:
        with h5py.File(src_h5, "r", locking=False) as fs, h5py.File(tmp, "w") as fd:
            N = int(fs.attrs.get("num_frames", fs["intrinsics"].shape[0]))
            H = int(fs.attrs.get("height", 512))
            W = int(fs.attrs.get("width", 512))
            pids = [x.decode() if isinstance(x, bytes) else str(x) for x in fs["point_ids"][:]]
            vids = [x.decode() if isinstance(x, bytes) else str(x) for x in fs["view_ids"][:]]

            # copy attrs, override normal provenance
            for k, v in fs.attrs.items():
                fd.attrs[k] = v
            fd.attrs["has_moge_normal"] = True
            fd.attrs["has_gt_normal"] = False
            fd.attrs["normal_source"] = "moge"
            fd.attrs["normal_encoding"] = "uint8"
            fd.attrs["format_version"] = int(fs.attrs.get("format_version", 2)) + 1

            # copy every dataset verbatim EXCEPT `normal` (re-grafted below)
            for name in fs.keys():
                if name == "normal":
                    continue
                fs.copy(name, fd, name=name)

            # graft MoGe normal (uint8). Match by (point_id, view_id).
            normal_ds = fd.create_dataset(
                "normal", shape=(N, H, W, 3), dtype=np.uint8,
                chunks=(1, H, W, 3), **COMPRESSION,
            )
            for i in range(N):
                mp = moge_npy_path(src_root, building, pids[i], vids[i])
                try:
                    nm = np.load(mp).astype(np.float32)   # [H,W,3] unit
                    if nm.shape[:2] != (H, W):
                        import cv2
                        nm = cv2.resize(nm, (W, H), interpolation=cv2.INTER_NEAREST)
                    normal_ds[i] = encode_normal_u8(nm)
                except Exception:
                    miss += 1
                    normal_ds[i] = np.full((H, W, 3), 128, dtype=np.uint8)  # invalid->128 (decodes to 0)
            fd.attrs["moge_missing_frames"] = int(miss)
            fd.flush()
        os.replace(tmp, dst_h5)
    except BaseException:
        if osp.exists(tmp):
            try:
                os.remove(tmp)
            except Exception:
                pass
        raise

    for _ in range(8):
        try:
            with h5py.File(dst_h5, "r", locking=False) as fc:
                assert fc.attrs.get("normal_source") == "moge"
            print(f"[taskonomy] wrote {dst_h5}  (N={N}, moge_missing={miss})")
            return "ok"
        except (OSError, FileNotFoundError, AssertionError):
            time.sleep(2.0)
    print(f"[taskonomy] WARN verify lagged (written OK): {dst_h5}")
    return "ok"


def _worker(h5_root, building, src_root, out_root, overwrite):
    try:
        src_h5 = osp.join(h5_root, building + ".h5")
        dst_h5 = osp.join(out_root, building + ".h5")
        return (building, repack_building(src_h5, building, src_root, dst_h5, overwrite), None)
    except Exception as e:
        return (building, "error", f"{type(e).__name__}: {e}\n{traceback.format_exc()}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Re-pack Taskonomy H5: GT normal -> MoGe uint8.")
    ap.add_argument("--h5_root", required=True)
    ap.add_argument("--src_root", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--buildings", default=None, help="Comma-separated building names.")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--shard", default=None)
    args = ap.parse_args(argv)

    if args.buildings:
        buildings = [b.strip() for b in args.buildings.split(",")]
    else:
        buildings = sorted(fn[:-3] for fn in os.listdir(args.h5_root)
                           if fn.endswith(".h5") and not fn.startswith("cached_metadata"))
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        buildings = buildings[i::n]
    if args.limit:
        buildings = buildings[: args.limit]
    print(f"[taskonomy] {len(buildings)} buildings -> {args.out_root}", flush=True)

    os.makedirs(args.out_root, exist_ok=True)
    t0 = time.time()
    ok = skip = err = 0
    with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
        futs = {pool.submit(_worker, args.h5_root, b, args.src_root, args.out_root, args.overwrite): b
                for b in buildings}
        for n, fut in enumerate(as_completed(futs), 1):
            tag, status, msg = fut.result()
            ok += status == "ok"; skip += status == "skip"; err += status == "error"
            if status == "error":
                print(f"[taskonomy][ERROR] {tag}\n{msg}", flush=True)
            if n % 10 == 0 or n == len(buildings):
                el = time.time() - t0
                print(f"[taskonomy] {n}/{len(buildings)} ok={ok} skip={skip} err={err} "
                      f"{n/max(el,1):.2f} bld/s", flush=True)
    print(f"[taskonomy] DONE ok={ok} skip={skip} err={err} total={len(buildings)}")


if __name__ == "__main__":
    main()
