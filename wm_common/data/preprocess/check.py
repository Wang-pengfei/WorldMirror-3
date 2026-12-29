"""Check a bounded sample of H5 scenes without constructing a complete scene index."""

import argparse
import json
from pathlib import Path

import cv2
import h5py
import numpy as np

from wm_common.data.storage.handles import open_readonly
from wm_common.data.storage.index import MULTI_STREAM, camera_index

from ..storage.index import files_for
from wm_common.data.sampling import SOURCES
from wm_common.data.storage.frames import FrameReader
from wm_common.data.storage.schema import DEFAULT_CAMERA, DIRECTIONS, FILTERED_ROWS, check_frame, check_source, check_stream, select


def sample_ids(n, count, rng):
    if count is None or count >= n:
        return range(n)
    if count == 0:
        return []
    # One draw per stratum avoids concentrating checks in a single time range.
    return [int(rng.integers(i * n // count, (i + 1) * n // count)) for i in range(count)]


def inspect(path, source, frames, rng, *, streams=None):
    checked = 0
    valid = 0
    with open_readonly(path) as f:
        check_source(f, source)
        cameras = (
            [key for key in f if key.startswith("cam") and isinstance(f[key], h5py.Group)]
            if source == "kitti360"
            else [DEFAULT_CAMERA.get(source) if not f.attrs.get("rgbd_schema") else None]
        )
        if streams is None and source in MULTI_STREAM and not f.attrs.get("rgbd_schema"):
            _, streams = camera_index(f, source)
        rows = None
        if not f.attrs.get("rgbd_schema") and source in FILTERED_ROWS:
            group, rows = select(f, source, None)
            cameras = [group.name.strip("/") or None]
        if f.attrs.get("rgbd_schema") and source == "kitti360" and set(cameras) != {"cam0", "cam1"}:
            raise ValueError("Expected cam0 and cam1")
        if not cameras:
            raise ValueError("No KITTI-360 camera groups")
        total = 0
        channels = streams.get("channels") if isinstance(streams, dict) else None
        selected = channels or [dict(group=key) for key in cameras]
        for channel in selected:
            camera = channel["group"]
            g = f[camera] if camera else f
            n, _, _ = check_stream(g, camera is not None)
            if channels:
                n = channel["size"]
                rows = channel["rows"] if "rows" in channel else range(channel["offset"], channel["offset"] + n)
                total = max(total, n)
            else:
                if rows is not None:
                    n = len(rows)
                total += n
            directions = int(g.attrs.get("num_directions", 6)) if source == "tartanground" else 1
            if (
                f.attrs.get("rgbd_schema")
                and source == "tartanground"
                and g.attrs.get("num_directions") != 6
            ):
                raise ValueError("Expected six directions")
            if not 1 <= directions <= len(DIRECTIONS) or n % directions:
                raise ValueError("Invalid direction-major frame count")
            reader = FrameReader(g)
            for direction in range(directions):
                length = n // directions
                for t in sample_ids(length, frames, rng):
                    i = direction * length + t
                    try:
                        if rows is not None:
                            i = int(rows[i])
                        rgb, z, raw = reader.read_raw(i)
                        check_frame(rgb, z, g["intrinsics"][i], g["poses"][i], raw)
                    except (ValueError, OSError, cv2.error) as exc:
                        raise ValueError(f"{g.name} row {i}: {exc}") from exc
                    checked += 1
                    valid += int(np.any(z > 0))
        if checked and not valid:
            raise ValueError("No positive depth in sampled frames")
        return {
            "rows": total,
            "checked_frames": checked,
            "frames_with_depth": valid,
            "indexable": total >= 64,
        }


def audit(root, source, files, frames, seed):
    rng = np.random.default_rng(seed)
    entries = None
    if root.is_file():
        paths = [root]
        folder = root.parent
    else:
        folder = root / source
        cache = root / (source + ".json")
        if cache.exists() and files is not None:
            entries = json.loads(cache.read_text())
            paths = [folder / item[0] for item in entries]
        else:
            paths = sorted(files_for(folder, source), key=str)
    if not paths:
        raise ValueError(f"No H5 scenes in {folder}")
    results = []
    for i in sample_ids(len(paths), files, rng):
        path = paths[i]
        try:
            if not path.resolve().is_relative_to(folder.resolve()):
                raise ValueError("File outside source directory")
            result = inspect(path, source, frames, rng, streams=entries[i][2] if entries else None)
            if entries is not None:
                expected = int(entries[i][1]) + (63 if source not in ("kitti360", "tartanground") else 0)
                if expected != result["rows"]:
                    raise ValueError(
                        f"Stale scene index, expected {expected} rows, found {result['rows']}"
                    )
        except (KeyError, OSError, ValueError, TypeError, RuntimeError) as exc:
            result = {"error": str(exc)}
        results.append({"index": i, "file": str(path.relative_to(folder)), **result})
    return {
        "source": source,
        "seed": seed,
        "available_files": len(paths),
        "checked_files": len(results),
        "checked_frames": sum(r.get("checked_frames", 0) for r in results),
        "failed_files": sum("error" in r for r in results),
        "files": results,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Data root or a single H5 file")
    parser.add_argument("source", choices=[x[0] for x in SOURCES.values()])
    parser.add_argument("--files", type=int, default=3)
    parser.add_argument(
        "--frames", type=int, default=3, help="Rows per camera or direction, 0 for headers only"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--full", action="store_true", help="Read every row of every file")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    if args.files < 1 or args.frames < 0 or args.seed < 0:
        parser.error("Use positive file counts and nonnegative frame counts and seed")
    report = audit(
        args.root,
        args.source,
        None if args.full else args.files,
        None if args.full else args.frames,
        args.seed,
    )
    if args.report:
        with args.report.open("x") as output:
            json.dump(report, output, indent=2)
    print(json.dumps(report))
    if report["failed_files"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
