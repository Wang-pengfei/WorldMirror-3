"""Index H5 scenes without loading pickled Python objects."""

from dataclasses import dataclass
import json
import re

import numpy as np

from ..registry import canonical
from .handles import open_readonly
from .schema import CAMERA_ROWS, DEFAULT_CAMERA, FACE_ROWS, FILTERED_ROWS, LEGACY_DIRECT, check_source, check_stream, identify, select

START_CACHES = {
    "ase": "ase_h5_v1",
    "midair": "midair_h5",
    "tartanair": "tartanair_h5_v1",
    "tartanair_v2": "tartanair_h5_v1",
}


def files_for(root, source):
    if source in ("midair", "ase"):
        files = root.glob("*.h5")
    elif source in ("tartanair", "tartanair_v2"):
        modes = ("Easy", "Hard") if source == "tartanair" else ("easy", "hard")
        files = (p for p in root.glob("*/*/*.h5") if p.parent.name in modes)
    else:
        files = root.rglob("*.h5")
    for path in files:
        if path.name.startswith((".", "cached_metadata")) or (
            source not in ("midair", "ase") and path.name.startswith("_")
        ):
            continue
        yield path


@dataclass(frozen=True)
class Scene:
    path: str
    layout: str
    frames: int
    streams: int | dict

    def temporal_record(self, source):
        """Preserve the exact three-field index consumed by existing plans."""
        if self.frames < 64:
            return None
        starts = self.frames if source in ("kitti360", "tartanground") else self.frames - 63
        return self.path, starts, self.streams


def filtered_stream(file, source):
    """Index one ordered camera or face without copying its RGB-D storage."""
    group, rows = select(file, source, None)
    n, _, _ = check_stream(group)
    field = "face_idx" if "face_idx" in group else "cam_idx" if "cam_idx" in group else "frame_names"
    if rows is None or group[field].shape != (n,):
        raise ValueError(f"Invalid {source} frame table in {file.filename}")
    if "frame_idx" in group:
        ids = group["frame_idx"]
        if ids.shape != (n,) or ids.dtype.kind not in "iu":
            raise ValueError(f"Invalid frame_idx in {file.filename}")
        ids = ids[:][rows]
        if np.any(ids[1:] <= ids[:-1]):
            raise ValueError(f"Unordered {source} frames in {file.filename}")
    # Contiguous camera tables need just an offset, even for long scenes.
    streams = {"group": group.name.strip("/") or None}
    if len(rows) and rows[-1] - rows[0] + 1 == len(rows):
        streams["offset"] = int(rows[0])
    else:
        streams["rows"] = rows.tolist()
    return len(rows), streams


SCANPP = {"scannetpp_dslr", "scannetpp_dslr_iphone"}
MULTI_STREAM = FILTERED_ROWS | SCANPP | {"behavior1k", "kitscenes"}


def pose_segments(poses, names):
    """ScanNet++ production cuts in device-local H5 order, before stride-one sampling."""
    poses = np.asarray(poses, dtype=np.float64)
    translation = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
    rotations = poses[:, :3, :3]
    relative = rotations[:-1].transpose(0, 2, 1) @ rotations[1:]
    angles = np.degrees(np.arccos(np.clip((np.trace(relative, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    positive = translation[translation > 1e-8]
    limit = max(5 * np.median(positive), 1e-6) if positive.size else 1e-6
    cuts = (translation > limit) | (angles > 20)
    numbers = [re.search(r"(\d+)$", name) for name in names]
    if all(numbers):
        gaps = np.diff([int(match[1]) for match in numbers])
        positive = gaps[gaps > 0]
        if positive.size:
            cuts |= (gaps <= 0) | (gaps > max(1, 5 * np.median(positive)))
    bounds = np.r_[0, np.flatnonzero(cuts) + 1, len(poses)]
    return [(int(a), int(b)) for a, b in zip(bounds, bounds[1:]) if b - a >= 64]


def camera_index(file, source, *, segment=True):
    """Keep one scene quota. A clip samples just one eligible camera or face."""
    channels = []

    def add(group, name, rows, weight=1.0):
        n = len(rows)
        if n < 64:
            return
        if "frame_idx" in group:
            ids = group["frame_idx"]
            if ids.shape != (len(group["rgb"]),) or ids.dtype.kind not in "iu":
                raise ValueError(f"Invalid frame_idx in {file.filename}")
            ids = ids[:][rows]
            if np.any(ids[1:] <= ids[:-1]):
                raise ValueError(f"Unordered {name} frames in {file.filename}")
        channel = dict(group=group.name.strip("/") or None, name=name, size=n, weight=weight)
        if source == "kitscenes":
            channel["portrait"] = bool(group.attrs["height"] > group.attrs["width"])
        if rows[-1] - rows[0] + 1 == n:
            channel["offset"] = int(rows[0])
        else:
            channel["rows"] = rows.tolist()
        channels.append(channel)

    if source in DEFAULT_CAMERA:
        for name in sorted(file):
            if not name.startswith("cam") or not name[3:].isdigit():
                continue
            group = file[name]
            if "rgb" not in group or len(group["rgb"]) < 64:
                continue
            n, _, _ = check_stream(group, camera=True)
            weight = 1.0
            if source == "behavior1k":
                weight = 7.0 if group.attrs.get("camera_name") == "head" or name == "cam2" else 1.5
            add(group, name, np.arange(n), weight)
    else:
        group, _ = select(file, source, None)
        n, _, _ = check_stream(group)
        if source in SCANPP:
            names = group["frame_names"].asstr()[:]
            if len(names) != n:
                raise ValueError(f"Invalid frame names in {file.filename}")
            dslr = np.array(["DSC" in name for name in names])
            for name, mask in (("dslr", dslr), ("iphone", ~dslr)):
                ids = np.flatnonzero(mask)
                if len(ids) < 64:
                    continue
                if not segment:
                    add(group, name, ids)
                    continue
                runs = pose_segments(group["poses"][:][ids], names[ids])
                # Equal device prior, inverse segment length within each device.
                total = sum(1 / (b - a) for a, b in runs)
                for a, b in runs:
                    add(group, name, ids[a:b], 1 / ((b - a) * total))
        else:
            field = "cam_idx" if source in CAMERA_ROWS else "face_idx"
            ids = group[field][:]
            if ids.shape != (n,) or ids.dtype.kind not in "iu" or np.any(ids < 0):
                raise ValueError(f"Invalid {field} in {file.filename}")
            names = json.loads(group.attrs.get("face_names", "[]")) if source in FACE_ROWS else []
            for i in np.unique(ids):
                name = names[i] if len(names) > i else str(i)
                weight = 0.05 if name.lower() in ("up", "down", "top", "bottom") else 1.0
                add(group, name, np.flatnonzero(ids == i), weight)
    streams = {"channels": channels}
    if segment and source in SCANPP:
        streams["pose_segments"] = True
    return max((ch["size"] for ch in channels), default=0), streams


def catalog(root, source, *, temporal=False):
    """List physical scenes, including single images, without decoding RGB."""
    source = canonical(source)
    if not root.exists():
        raise FileNotFoundError(root)
    files = training_files if temporal else files_for
    paths = [root] if root.is_file() else sorted(files(root, source), key=str)
    for path in paths:
        with open_readonly(path) as f:
            layout = identify(f, source)
            if temporal:
                check_source(f, source)
            if layout.startswith("legacy-") and source in MULTI_STREAM:
                size, streams = camera_index(f, source)
            elif layout == "legacy-cameras" and source in DEFAULT_CAMERA:
                key = DEFAULT_CAMERA[source]
                group = f[key]
                size, _, _ = check_stream(group, camera=True)
                if temporal and np.any(np.diff(group["frame_idx"][:].astype(np.int64)) <= 0):
                    raise ValueError(f"Unordered {key} frames in {path}")
                streams = {key: size}
            elif source == "kitti360":
                streams = {
                    name: len(f[name]["frame_idx"])
                    for name in f
                    if name.startswith("cam") and len(f[name]["frame_idx"])
                }
                size = sum(streams.values())
            else:
                size = len(f["intrinsics"])
                if int(f.attrs.get("num_frames", size)) != size:
                    raise ValueError(f"Incorrect frame count in {path}")
                streams = int(f.attrs.get("num_directions", 6)) if source == "tartanground" else 1
                if streams < 1 or size % streams:
                    raise ValueError(f"Invalid direction count in {path}")
                if temporal and layout.startswith("legacy-") and source not in LEGACY_DIRECT:
                    check_stream(f)
                    for field in ("frame_indices", "frame_idx", "timestamps_ns"):
                        if field in f:
                            ids = f[field][:]
                            if ids.shape != (size,) or np.any(ids[1:] <= ids[:-1]):
                                raise ValueError(f"Unordered {field} in {path}")
                if temporal and source in ("scannet", "co3d") and layout.startswith("legacy-"):
                    if "frame_names" not in f or len(f["frame_names"]) != size:
                        raise ValueError(f"Missing {source} frame order in {path}")
                    names = f["frame_names"].asstr()[:]
                    ids = [int(name.split(".")[0]) for name in names]
                    if any(a >= b for a, b in zip(ids, ids[1:])):
                        raise ValueError(f"Unordered {source} frames in {path}")
            filename = path.name if root.is_file() else str(path.relative_to(root))
            if (temporal and source == "matrixcity" and layout == "legacy-dense"
                    and path.parent.name in ("aerial", "street")):
                from ..matrixcity import topology

                domain = path.parent.name
                if not topology(path.resolve(), domain):
                    continue
                streams = {"matrixcity": domain}
            record = Scene(filename, layout, size, streams)
        yield record


def training_files(root, source):
    """Respect known native train splits while keeping explicit indexes replayable."""
    split = {"ddad": "train", "dsec": "train", "pandaset": "train", "waymo_v2": "training"}.get(source)
    for path in files_for(root, source):
        parts = path.relative_to(root).parts
        if split and len(parts) > 1 and parts[0] in {"train", "training", "val", "validation", "test", "testing"}:
            if parts[0] != split:
                continue
        if source == "vkitti2" and parts[0] == "Scene20":
            continue
        yield path


def scan(root, source):
    for scene in catalog(root, source, temporal=True):
        entry = scene.temporal_record(source)
        if entry is not None:
            yield entry


def scenes(root, name):
    name = canonical(name)
    folder = root / name
    path = root / (name + ".json")
    if path.exists():
        entries = json.loads(path.read_text())
        if not isinstance(entries, list):
            raise ValueError(f"Expected a scene index in {path}")
        for item in entries:
            if (not isinstance(item, list) or len(item) != 3 or not isinstance(item[0], str)
                    or not item[0] or item[0].startswith("/") or ".." in item[0].split("/")
                    or type(item[1]) is not int or item[1] < 0):
                raise ValueError(f"Invalid scene record in {path}")
        return entries
    if name in START_CACHES:
        tag = START_CACHES[name]
        cache = folder / f"cached_metadata_{tag}_320views_repeat-foldback-min64.h5"
        if not cache.exists():
            return list(scan(folder, name))
        with open_readonly(cache) as f:
            starts = f["start_img_ids"][:]
            counts = np.bincount(f["sceneids"][:][starts], minlength=len(f["scenes"]))
            names = f["scenes"].asstr()[:]
            if name == "midair":
                names = [p.replace("/", "__").replace("|", "__") for p in names]
            return [(p + ".h5", n, 1) for p, n in zip(names, counts, strict=True)]
    return list(scan(folder, name))
