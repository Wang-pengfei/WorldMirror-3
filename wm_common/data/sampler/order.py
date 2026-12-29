"""Schedule whole batches, preserving the per-rank pairing within each row."""

import numpy as np


def interleave(counts, seed):
    """Place batches with the same source histogram evenly, with random phase."""
    rng = np.random.default_rng(seed)
    _, groups, sizes = np.unique(counts, axis=0, return_inverse=True, return_counts=True)
    groups = groups.ravel()
    perm = rng.permutation(len(groups))
    order = perm[np.argsort(groups[perm], kind="stable")]
    start = np.cumsum(sizes) - sizes
    phase = rng.random(len(sizes))
    g = groups[order]
    time = (np.arange(len(order)) - start[g] + phase[g]) / sizes[g]
    return order[np.argsort(time, kind="stable")]


def metrics(counts):
    """Worst deviation across sources and all contiguous windows, in percentage points."""
    total = counts.sum(axis=1).cumsum()
    targets = counts.sum(axis=0) / total[-1]
    out = {}
    delta = np.zeros(len(total) + 1)
    gaps = []
    for col, p in zip(counts.T, targets):
        if not p:
            continue
        delta[1:] = col.cumsum() - total * p
        gaps.append(int(np.diff(np.r_[-1, np.flatnonzero(col), len(col)]).max() - 1))
        out["prefix_slots"] = max(out.get("prefix_slots", 0), float(np.abs(delta).max()))
        for w in (100, 1000, 10000):
            if w > len(total):
                continue
            key = f"window_{w}_pp"
            err = (delta[w:] - delta[:-w]) / (total[w - 1 :] - np.r_[0, total[:-w]])
            out[key] = max(out.get(key, 0), float(np.abs(err).max() * 100))
    out["max_gap_steps"] = max(gaps)
    return out
