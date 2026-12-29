"""Pack a bounded interactive preview while passing full-resolution frames to the exporter."""
import json
import struct
from time import monotonic

import cv2
import numpy as np

from .filters import point_flags

BLOCK = 8
POINTS = 2_000_000


class InputError(ValueError):
    pass


def publish(stream, meta, arrays, start, n):
    # Offsets are global, the payload contains only this block's points.
    header = dict(start=start, total=n, capacity=max(POINTS, n), wh=meta["wh"], sheetSize=BLOCK, pointFlags=True)
    for key in ("times", "poses", "K", "offsets"):
        header[key] = meta[key][start:]
    raw = json.dumps(header, allow_nan=False).encode()
    tmp = stream / "block.tmp"
    with tmp.open("wb") as out:
        out.write(struct.pack("<I", len(raw)))
        out.write(raw)
        for array in arrays:
            out.write(np.concatenate(array[start:]).tobytes())
    tmp.rename(stream / f"block-{start//BLOCK}.bin")


def preview_rows(folder, rows, progress, stream, sky):
    # Store source pixels for deferred masks. scene.bin is also the PLY source.
    with (folder / "pixels.bin").open("wb") as pixels:
        yield from _preview_rows(folder, rows, progress, stream, sky, pixels)


def _preview_rows(folder, rows, progress, stream, sky, pixels):
    meta = dict(skyReady=sky is not None, times=[], poses=[], K=[], offsets=[0], sheetSize=BLOCK, pointFlags=True)
    rng = np.random.default_rng(160000)
    points, colors, ranks, flags, sheets = [], [], [], [], []
    started = monotonic()
    for i, (image, timestamp, row, n) in enumerate(rows):
        _, h, w = image.shape
        meta["wh"] = [w, h]
        meta["times"].append(timestamp)
        if stream is None:
            progress(f"Preparing view {i+1} / {n}", stage="pack", done=n)
        rgb = image.permute(1, 2, 0).mul(255).round().byte().numpy()
        pose, K, depth, conf = (row[k].float().numpy() for k in
                                ("camera_poses", "camera_intrs", "depth", "depth_conf"))
        depth, conf = depth.reshape(h, w), conf.reshape(h, w)
        if not all(np.isfinite(a).all() for a in (pose, K, depth, conf)):
            raise ValueError("Non-finite prediction")
        meta["poses"].append(pose.tolist())
        meta["K"].append(K.tolist())
        ids = np.flatnonzero(depth > 0)
        if not len(ids):
            raise ValueError("No positive depth")
        ids = rng.choice(ids, min(len(ids), max(1, POINTS // n)), replace=False)
        y, x = np.unravel_index(ids, depth.shape)
        rays = np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(K[:3, :3]).T
        xyz = (rays * depth[y, x, None]) @ pose[:3, :3].T + pose[:3, 3]
        ids.astype("<u4").tofile(pixels)
        points.append(xyz.astype("<f4"))
        colors.append(rgb[y, x])
        flags.append(point_flags(rgb, depth, sky, levels=True)[y, x])
        scores = conf[y, x]
        rank = np.searchsorted(np.sort(scores), scores, side="right")
        ranks.append(np.rint(rank * (255 / len(ids))).astype("u1"))
        meta["offsets"].append(meta["offsets"][-1] + len(ids))

        def small(a):
            return cv2.resize(a, (320, 180), interpolation=cv2.INTER_AREA)

        dep = small(depth)
        lo, hi = np.percentile(dep, [1, 99])
        dep = ((hi-dep) * (255/max(hi-lo, 1e-6))).clip(0, 255).astype("u1")
        cf = cv2.normalize(small(conf), None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        sheets.append(np.hstack((small(rgb)[:, :, ::-1], cv2.applyColorMap(dep, cv2.COLORMAP_TURBO),
                                 cv2.cvtColor(cf, cv2.COLOR_GRAY2BGR))))
        if len(sheets) == BLOCK or i == n-1:
            name = f"scene-{i//BLOCK}.jpg"
            ok, jpeg = cv2.imencode(".jpg", np.vstack(sheets), [cv2.IMWRITE_JPEG_QUALITY, 86])
            if not ok:
                raise OSError("Cannot write preview sheet")
            (folder / name).write_bytes(jpeg)
            if stream is not None:
                (stream / name).write_bytes(jpeg)
                publish(stream, meta, (points, colors, ranks, flags), i+1-len(sheets), n)
                progress(f"Reconstructing · {i+1} / {n}", blocks=i//BLOCK+1,
                         **({"first_block_s": monotonic()-started} if i < BLOCK else {}))
            sheets.clear()
        yield image, dict(camera_poses=pose, camera_intrs=K, depth=depth, depth_conf=conf)
    if not points or len(points) != n:
        raise InputError("Incomplete frame sequence.")
    xyz = np.concatenate(points)
    meta["bounds"] = np.percentile(xyz, [1, 99], axis=0).tolist()
    with (folder / "scene.bin").open("wb") as out:
        for array in (xyz, np.concatenate(colors), np.concatenate(ranks), np.concatenate(flags)):
            array.tofile(out)
    (folder / "scene.json").write_text(json.dumps(meta, allow_nan=False))
