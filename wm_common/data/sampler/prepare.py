"""Resolve physical selections, reading each scene's encoded reference frames together."""

import hashlib
import itertools
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO

import hdf5plugin  # noqa: F401
import numpy as np
from PIL import Image

from wm_common.data.storage.handles import open_readonly

from wm_common.data.sampling import SOURCES, frame_digest, frame_rows
from wm_common.data.storage.index import camera_index, filtered_stream
from wm_common.data.storage.schema import FILTERED_ROWS, check_source, check_stream, rgb_field


def capacities(source, entries):
    if source == 10:
        return np.array([max(streams.values()) for _, _, streams in entries])
    if source == 23:
        return np.array([int(size) // directions for _, size, directions in entries])
    return np.array([int(size) + 63 for _, size, _ in entries])


def candidates(entries, capacity, required):
    ids = np.flatnonzero(capacity >= required)
    ends = np.cumsum([entries[i][1] for i in ids], dtype=np.int64)
    return ids, ends


def choose(source, entries, pool, n, limit, rng, folder=None, walk_limit=None):
    if isinstance(pool, list):
        pool = pool[int(rng.integers(len(pool)))]
    ids, ends = pool
    for _ in range(64):
        pos = int(rng.integers(ends[-1]))
        j = int(ends.searchsorted(pos, side="right"))
        scene = int(ids[j])
        filename, size, streams = entries[scene]
        start = pos - int(ends[j] - size)
        seed = int(rng.integers(2**31))
        path = None
        if source == 11 and isinstance(streams, dict) and "matrixcity" in streams:
            path = (folder / filename).resolve()
            if not path.is_relative_to(folder):
                raise ValueError("Scene outside dataset root")
        key, rows = frame_rows(
            source, start, int(size), streams, n, np.random.default_rng(seed), bounded=True, path=path, native=True
        )
        repeated = n - len(set(rows))
        allowed = walk_limit if path is not None and walk_limit is not None else limit
        if repeated <= n * allowed + 1e-9:
            identity = frame_digest(key, rows)
            return (source, scene, start, seed, repeated, identity), (filename, key, rows[0])
    raise ValueError(f"No valid selection for source {source}, length {n}")


def probe(job):
    path, selections = job
    result = []
    with open_readonly(path) as file:
        streams = {}
        for index, key, first, source, entry in selections:
            token = source, key
            if token not in streams:
                name = SOURCES[source][0]
                check_source(file, name)
                if isinstance(entry[2], dict) and "channels" in entry[2]:
                    n, expected = camera_index(file, name, segment=entry[2].get("pose_segments", False))
                    if entry[1] != n - 63 or entry[2] != expected:
                        raise ValueError(f"Stale camera or face index for {name} in {path}")
                elif name in FILTERED_ROWS and not file.attrs.get("rgbd_schema"):
                    n, expected = filtered_stream(file, name)
                    if entry[1] != n - 63 or entry[2] != expected:
                        raise ValueError(f"Stale camera or face index for {name} in {path}")
                group = file[key] if key else file
                check_stream(group, camera=key is not None)
                streams[token] = group[rgb_field(group, training=True)]
            data = np.asarray(streams[token][first], np.uint8).tobytes()
            with Image.open(BytesIO(data)) as ref:
                result.append((index, ref.width, ref.height, hashlib.sha256(data).hexdigest()))
    return result


def prepare(root, sources, entries, capacities, matrix, minimum, repeat, rng, workers, dp, walk_limit=None):
    jobs = defaultdict(list)
    records = []
    offsets = [0]
    for j, column in enumerate(matrix.T):
        n = minimum + j
        for source, count in zip(sources, column):
            if not count:
                continue
            pool = candidates(entries[source], capacities[source], n * (1 - repeat) - 1e-9)
            if source == 11 and all(isinstance(e[2], dict) and "matrixcity" in e[2] for e in entries[source]):
                # Production samples domains uniformly, then eligible starts within a domain.
                ids, _ = pool
                pool = []
                for domain in ("aerial", "street"):
                    group = [i for i in ids if entries[source][i][2]["matrixcity"] == domain]
                    if group:
                        pool.append((group, np.cumsum([entries[source][i][1] for i in group])))
            folder = (root / SOURCES[source][0]).resolve()
            seen = set()
            for slot in range(count):
                if slot % dp == 0:
                    seen.clear()
                    orientation = None
                for _ in range(64):
                    fields, (filename, key, first) = choose(
                        source, entries[source], pool, n, repeat, rng, folder, walk_limit
                    )
                    identity = (filename, fields[5])
                    if identity in seen:
                        continue
                    # KITScenes mixes portrait and landscape cameras. Draw the
                    # orientation once per replica group, then distinct clips.
                    streams = entries[source][fields[1]][2]
                    if isinstance(streams, dict) and "channels" in streams and key:
                        portrait = next((c["portrait"] for c in streams["channels"]
                                         if c["group"] == key and "portrait" in c), None)
                        if orientation is not None and portrait != orientation:
                            continue
                        orientation = portrait
                    break
                # Packing may still find a distinct sequence from another source.
                seen.add(identity)
                path = folder / filename
                if path not in jobs and not path.resolve().is_relative_to(folder):
                    raise ValueError("Scene outside dataset root")
                jobs[path].append((len(records), key, first, source, entries[source][fields[1]]))
                records.append(fields)
        offsets.append(len(records))
    print(f"Probing {len(records)} selections in {len(jobs)} files", flush=True)

    def collect(results):
        for group in results:
            for i, w, h, sha in group:
                records[i] += (w, h, sha)

    if workers == 1:
        collect(map(probe, jobs.items()))
    else:
        with ProcessPoolExecutor(workers) as executor:
            collect(executor.map(probe, jobs.items(), chunksize=4))
    return [records[a:b] for a, b in itertools.pairwise(offsets)]
