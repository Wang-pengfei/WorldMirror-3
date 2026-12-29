"""Pack compatible raw RGB aspect ratios without splitting a global step."""

import math
from collections import defaultdict
from functools import lru_cache

import numpy as np

from .balance import PATCH
from .order import interleave


@lru_cache(maxsize=16384)
def resolution(cells, low, high, retention):
    """Find a patch grid near the raw ratio, relaxing in 1% increments only as needed."""
    # A common ratio must lie in [high * retention, low / retention].
    if high * retention > low / retention + 1e-12:
        return None
    target = math.sqrt(low * high)
    best = None
    for h in range(1, int(math.sqrt(cells / (high * retention))) + 1):
        upper = min(cells // h, math.floor(h * low / retention + 1e-10))
        lower = max(1, math.ceil(h * high * retention - 1e-10))
        if upper < lower:
            continue
        # Nearest ratios define the smallest feasible relaxation for this height.
        for w in {
            min(upper, max(lower, math.floor(h * target))),
            min(upper, max(lower, math.ceil(h * target))),
        }:
            factor = max(high * h / w, w / (h * low))
            tick = math.ceil((factor - 1) * 100 - 1e-9)
            # Prefer a useful area over a tiny exact rational approximation.
            key = (max(1, tick), -w * h, factor, w, h)
            if best is None or key < best:
                best = key
    if best is None:
        return None
    return best[-2] * PATCH, best[-1] * PATCH


def identity(record):
    return record[0], record[1], record[5]


def ratio(record):
    return record[6] / record[7]


def pack_length(records, batches, dp, retention, rng, reserve=None):
    """Use the most populous compatible pool first. Repair small residual pools last."""
    groups = defaultdict(list)
    rng.shuffle(records)
    for record in records:
        groups[ratio(record)].append(record)
    # Randomize within a size tier to avoid correlating sources with pixel budgets.
    batches = list(batches)
    if len(batches) > 1:
        rng.shuffle(batches)
    for size, pixels in sorted(batches, key=lambda item: -item[0]):
        goal = size * dp
        cells = pixels // PATCH**2
        best = []
        for anchor in sorted(groups, key=lambda r: -len(groups[r])):
            if not groups[anchor]:
                continue
            selected, seen = [], set()
            low = high = anchor
            for r in sorted(groups, key=lambda r: abs(math.log(r / anchor))):
                dims = resolution(cells, min(low, r), max(high, r), retention)
                if not dims:
                    continue
                for i in range(len(groups[r]) - 1, -1, -1):
                    key = identity(groups[r][i])
                    if key in seen:
                        continue
                    seen.add(key)
                    selected.append((r, i))
                    low, high = min(low, r), max(high, r)
                    if len(selected) == goal:
                        break
                if len(selected) == goal:
                    break
            if len(selected) > len(best):
                best = selected
            if len(best) == goal:
                break
        if not best:
            raise ValueError(f"No compatible raw aspect ratio at {pixels} pixels")
        take = max(1, len(best) // dp * dp)
        chosen = [groups[r].pop(i) for r, i in best[:take]]
        if len(chosen) < goal:
            # Reuse other clips from this length before doing any more I/O.
            used = {identity(x) for x in chosen}
            low, high = min(map(ratio, chosen)), max(map(ratio, chosen))
            for candidate in records:
                r = ratio(candidate)
                if identity(candidate) not in used and resolution(
                    cells, min(low, r), max(high, r), retention
                ):
                    low, high = min(low, r), max(high, r)
                    chosen.append(candidate)
                    used.add(identity(candidate))
                    if len(chosen) == goal:
                        break
            if len(chosen) < goal and reserve is not None:
                # A rare aspect can be stranded. Redraw from the same source
                # and length once. Never duplicate a clip within this step.
                extra = reserve(chosen[0][0], goal)
                retry = next(pack_length(extra, [(size, pixels)], dp, retention, rng))
                if len(retry[0]) > len(chosen):
                    chosen = retry[0]
            if len(chosen) < dp:
                raise ValueError(f"Cannot form {dp} distinct compatible sequences at {pixels} pixels")
            chosen = chosen[:len(chosen) // dp * dp]
        rng.shuffle(chosen)
        ratios = list(map(ratio, chosen))
        w, h = resolution(cells, min(ratios), max(ratios), retention)
        yield chosen, w, h, pixels, goal


def pack(config, batches, records, *, reserve=None):
    settings = config["sampler"]
    dp = config["data_parallel_world_size"]
    rng = np.random.default_rng([config["seed"], 1])
    rows = []
    for n, (pool, shapes) in enumerate(zip(records, batches, strict=True), settings["frames"][0]):
        if not shapes:
            continue
        # Retain whole source quotas from fit_batches whenever all steps
        # at this length have the same capacity. Mixing first can strand
        # portrait clips and silently shrink a short-sequence source.
        by_source = defaultdict(list)
        for record in pool:
            by_source[record[0]].append(record)
        capacity = shapes[0][0] * dp
        groups = [(pool, shapes)]
        if (dp > 1 and all(size * dp == capacity for size, _ in shapes)
                and all(len(items) % capacity == 0 for items in by_source.values())):
            shuffled = list(shapes)
            rng.shuffle(shuffled)
            groups = []
            for items in by_source.values():
                count = len(items) // capacity
                groups.append((items, shuffled[:count]))
                del shuffled[:count]
        for items, budgets in groups:
            for chosen, w, h, pixels, goal in pack_length(
                items, budgets, dp, settings["min_crop_retention"], rng,
                None if reserve is None else lambda source, goal: reserve(source, n, goal),
            ):
                rows.append((n, w, h, pixels, chosen, goal))
    sources = sorted({x[0] for row in rows for x in row[4]})
    counts = np.zeros((len(rows), len(sources)), dtype=np.int32)
    for i, row in enumerate(rows):
        for item in row[4]:
            counts[i, sources.index(item[0])] += 1
    return [rows[i] for i in interleave(counts, config["seed"])]
