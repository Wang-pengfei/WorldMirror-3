"""Temporal indices, frame sequences and unordered view selection."""

import hashlib

import numpy as np

from .registry import SOURCES
from .digest import index_digest
from .storage.index import scenes
from .storage.schema import DEFAULT_CAMERA, FILTERED_ROWS


# (fixed-stride probability, maximum stride) for new temporal plans.
# MatrixCity A4 bypasses these defaults. ScanNet++ caps stride at one inside each run.
TEMPORAL_INTERVALS = {
    "a2d2": (0.7, 20),
    "adt": (0.9, 4),
    "ase": (0.9, 3),
    "bedlam": (0.5, 1),
    "behavior1k": (0.5, 12),
    "blendedmvs": (0.5, 20),
    "card": (0.7, 2),
    "co3d": (0.9, 4),
    "ddad": (0.7, 15),
    "dl3dv": (0.5, 20),
    "droid": (0.9, 3),
    "dsec": (0.7, 5),
    "gauuscene": (0.7, 20),
    "gtasfm": (0.5, 4),
    "holo360d": (0.5, 4),
    "hypersim": (0.5, 1),
    "kitscenes": (0.7, 10),
    "kitti360": (0.5, 12),
    "mapfree": (0.5, 30),
    "matrixcity": (0.5, 10),
    "midair": (0.5, 20),
    "mill19": (0.7, 20),
    "mvs_synth": (0.9, 2),
    "omnigame": (0.0, 25),
    "pandaset": (0.7, 15),
    "panocarla": (0.5, 12),
    "pointodyssey": (0.9, 5),
    "rawmantic": (1.0, 16),
    "scannet": (0.6, 30),
    "scannetpp_dslr": (0.5, 3),
    "scannetpp_dslr_iphone": (0.5, 3),
    "scenenet": (0.9, 10),
    "spring": (0.9, 5),
    "tartanair": (0.9, 20),
    "tartanair_v2": (0.9, 20),
    "tartanground": (0.7, 10),
    "uavscenes": (0.6, 15),
    "urbanscene3d": (0.6, 12),
    "vkitti2": (0.9, 5),
    "waymo_v2": (0.7, 10),
    "wildrgbd": (0.9, 4),
    "xperience": (0.9, 10),
}


def foldback(length, count, rng, stride_limit, start=None):
    if length == 1:
        return [0] * count
    pos = int(rng.integers(length)) if start is None else start
    direction = 1 if rng.integers(2) else -1
    stride = int(rng.integers(1, stride_limit + 1))
    result = [pos]
    while len(result) < count:
        boundary = length - 1 if direction > 0 else 0
        if pos != boundary:
            pos += direction * min(stride, abs(boundary - pos))
            result.append(pos)
        if pos == boundary:
            direction *= -1
            previous = stride
            while stride_limit > 1 and stride == previous:
                stride = int(rng.integers(1, stride_limit + 1))
    return result


def temporal(length, start, count, rng, prob, limit):
    if length < 1 or count < 1 or start < 0 or limit < 1:
        raise ValueError("Invalid temporal extent, start, count or stride")
    if count == 1:
        return [min(start, length - 1)]
    fixed = rng.random() < prob
    rng.random()  # The source draws video_prob even when it is one.
    if length < count:
        return foldback(length, count, rng, limit)
    first = min(start, length - count)
    upper = min(limit, (length - first - 1) // (count - 1))
    gaps = rng.integers(1, upper + 1, size=None if fixed else count - 1)
    return np.cumsum([first, *np.broadcast_to(gaps, count - 1)]).tolist()


def face_index(names, rng):
    weights = np.array([0.05 if x.lower() in ("up", "down", "top", "bottom") else 1.0 for x in names])
    return int(rng.choice(len(names), size=1, replace=False, p=weights / weights.sum())[0])


def frame_rows(source, start, length, streams, count, rng, *, bounded=False, path=None, native=False):
    def sequence(n, first, prob, limit):
        if bounded and n < count:
            # Visit every available frame before reversing at the endpoint.
            cycle = [*range(n), *range(n - 2, 0, -1)]
            return [cycle[i % len(cycle)] for i in range(count)]
        if native:
            name = SOURCES[source][0]
            prob, limit = TEMPORAL_INTERVALS[name]
            if name.startswith("scannetpp"):
                limit = 1
        return temporal(n, first, count, rng, prob, limit)

    if isinstance(streams, dict) and "channels" in streams:
        channels = [c for c in streams["channels"] if c["size"] >= min(count, length + 63)]
        if not channels:
            raise ValueError("No eligible temporal camera")
        weights = np.array([c["weight"] for c in channels], dtype=np.float64)
        ch = channels[int(rng.choice(len(channels), p=weights / weights.sum()))]
        n = ch["size"]
        first = int(rng.integers(max(1, n - count + 1)))
        rows = sequence(n, first, 0.9, 1 if ch["name"] in ("dslr", "iphone") else 10)
        if "offset" in ch:
            return ch["group"], [ch["offset"] + i for i in rows]
        return ch["group"], [ch["rows"][i] for i in rows]

    if source == 11 and isinstance(streams, dict) and "matrixcity" in streams:
        from .matrixcity import walk

        return None, walk(path, streams["matrixcity"], count, rng)

    if source in SOURCES and source not in (10, 23):
        # The index counts starts with at least 64 frames remaining.
        rows = sequence(length + 63, start, 0.5 if source == 12 else 0.9, 1 if source == 1 else 10)
        key = None
        if isinstance(streams, dict) and SOURCES[source][0] in FILTERED_ROWS:
            key = streams["group"]
            if "offset" in streams:
                return key, [streams["offset"] + i for i in rows]
            return key, [streams["rows"][i] for i in rows]
        if isinstance(streams, dict):
            key = DEFAULT_CAMERA.get(SOURCES[source][0])
            if not key or streams != {key: length + 63}:
                raise ValueError(f"Invalid temporal camera index for {SOURCES[source][0]}")
        return key, rows

    rng.random()  # Select the only enabled mode (temporal).
    if source == 10:
        camera = str(rng.choice(list(streams)))
        n = streams[camera]
        ref = int(rng.integers(max(1, n - count + 1)))
        return camera, sequence(n, ref, 0.5, 6)
    if source != 23:
        raise ValueError(f"Unsupported Packed H5 dataset_id={source}")
    face = face_index(["front", "back", "left", "right", "top", "bottom"][:streams], rng)
    n = length // streams
    ref = int(rng.integers(max(1, n - count + 1)))
    frames = sequence(n, ref, 0.7, 5)
    return None, [face * n + i for i in frames]


class SceneIndex:
    def __init__(self, root, config):
        self.root = root
        self._cache = {}
        self.public = "sampler" in config
        self.native = config.get("native_frames", False)
        if self.public:
            self.digests = config["index_digests"]
            return
        self.offsets = np.cumsum([0] + [int(x.split()[0]) for x in config["datasets"]])

    def _mapping(self, source):
        name, _ = SOURCES[source]
        entries = scenes(self.root, name)
        if not entries:
            raise ValueError(f"No scenes under {self.root / name}")
        ends = np.cumsum([item[1] for item in entries])
        size = int(ends[-1])
        quota = int(self.offsets[source + 1] - self.offsets[source])
        rng = np.random.RandomState(777)
        indices = np.empty(quota, dtype=np.int64)
        for i in range(0, quota, size):
            indices[i : i + size] = rng.permutation(size)[: quota - i]
        return entries, ends, indices

    def select(self, selection, count):
        source = int(selection["dataset_id"])
        if source not in SOURCES:
            raise ValueError(f"Unsupported Packed H5 dataset_id={source}")
        name, label = SOURCES[source]
        if self.public:
            if source not in self._cache:
                entries = scenes(self.root, name)
                if index_digest(entries) != self.digests[str(source)]:
                    raise ValueError(f"Scene index changed for {name}")
                self._cache[source] = entries
            scene_id = int(selection["scene_id"])
            if not 0 <= scene_id < len(self._cache[source]):
                raise ValueError(f"Invalid scene index for {name}")
            entry = self._cache[source][scene_id]
            seed = int(selection["selection_seed"])
            path, key, rows = physical(
                self.root, source, entry, int(selection["start"]), count, seed, native=self.native
            )
            if frame_digest(key, rows) != selection["frames_sha256"].decode():
                raise ValueError("Frame selection changed")
            return path, key, rows, label, seed
        if source not in self._cache:
            self._cache[source] = self._mapping(source)
        entries, ends, indices = self._cache[source]
        local = int(selection["public_index"]) - int(self.offsets[source])
        if not 0 <= local < len(indices):
            raise ValueError("Public index outside dataset quota")
        mapped = int(indices[local])
        scene = int(ends.searchsorted(mapped, side="right"))
        entry = entries[scene]
        start = mapped - int(ends[scene] - entry[1])
        path, key, rows = physical(
            self.root, source, entry, start, count, int(selection["selection_seed"]), bounded=False
        )
        return path, key, rows, label, mapped


def frame_digest(camera, rows):
    sha = hashlib.sha256((camera or "").encode())
    sha.update(np.asarray(rows, dtype="<i8").tobytes())
    return sha.hexdigest()


def physical(root, source, entry, start, count, seed, *, bounded=True, native=False):
    filename, length, streams = entry
    folder = (root / SOURCES[source][0]).resolve()
    path = (folder / filename).resolve()
    if not path.is_relative_to(folder):
        raise ValueError("Scene outside dataset root")
    key, rows = frame_rows(
        source, start, int(length), streams, count, np.random.default_rng(seed), bounded=bounded, path=path, native=native
    )
    return path, key, rows


def unique_first_balanced_pad(values, target_size: int):
    """Keep every unique candidate, then cycle evenly to ``target_size``."""
    values = list(values)
    target_size = int(target_size)
    if target_size < 0:
        raise ValueError("target_size must be non-negative")
    if target_size == 0:
        return []
    if not values:
        raise ValueError("cannot pad an empty candidate list")
    if len(values) >= target_size:
        return values[:target_size]
    repeats = (target_size + len(values) - 1) // len(values)
    return (values * repeats)[:target_size]


def sample_unique_first(candidates, num_views, rng, p=None, label="views", *, strict=False):
    """Sample candidates without replacement, then balance-pad if allowed."""
    candidates = list(candidates)
    if not candidates:
        raise RuntimeError(f"no candidates available for {label}")
    unique_n = min(int(num_views), len(candidates))
    chosen_idx = rng.choice(
        len(candidates), size=unique_n, replace=False, p=p
    )
    chosen = [candidates[int(i)] for i in np.atleast_1d(chosen_idx)]
    if strict and unique_n < int(num_views):
        raise RuntimeError(f"strict_n found only {unique_n} unique {label} for N={num_views}")
    return unique_first_balanced_pad(chosen, num_views)
