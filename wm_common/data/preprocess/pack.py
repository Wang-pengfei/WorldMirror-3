"""Stream aligned per-frame RGB-D NPZ files into one native-resolution H5 trajectory."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from wm_common.data.storage import writer
from wm_common.data.sampling import SOURCES
from wm_common.data.storage.schema import DIRECTIONS


def _normal_factory():
    from ..depth_normals import Depth2Normal
    return Depth2Normal()


def image(path, flags=cv2.IMREAD_COLOR):
    data = cv2.imread(str(path), flags)
    if data is None:
        raise ValueError(f"Cannot decode {path}")
    if flags == cv2.IMREAD_COLOR:
        return cv2.cvtColor(data, cv2.COLOR_BGR2RGB)
    return data


def write_stream(group, frames, count, *, camera=False, relative=False):
    return writer.write_stream(group, frames, count, camera=camera, relative=relative,
                               normal_factory=_normal_factory)


def read_frames(paths):
    for path in paths:
        with np.load(path, allow_pickle=False) as frame:
            yield frame


def pack(source, folder, output, limit=None):
    if limit is not None and limit < 1:
        raise ValueError("Limit must be positive")
    if source == "kitti360":
        groups = {cam: sorted((folder / cam).glob("*.npz"))[:limit] for cam in ("cam0", "cam1")}
    elif source == "tartanground":
        sides = [sorted((folder / d).glob("*.npz"))[:limit] for d in DIRECTIONS]
        if not all([p.name for p in side] == [p.name for p in sides[0]] for side in sides):
            raise ValueError("Direction frame names must match")
        groups = {None: [p for side in sides for p in side]}
    else:
        groups = {None: sorted(folder.glob("*.npz"))[:limit]}
    publish(source, output, {cam: (read_frames(paths), len(paths)) for cam, paths in groups.items()})


def publish(source, output, streams, *, sparse=False, relative=False, enhanced=False):
    return writer.publish(source, output, streams, sparse=sparse, relative=relative,
                          enhanced=enhanced, normal_factory=_normal_factory)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=[x[0] for x in SOURCES.values()])
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, help="Maximum frames per direction or camera")
    args = parser.parse_args(argv)
    pack(args.source, args.folder, args.output, args.limit)
    print(args.output)


if __name__ == "__main__":
    main()
