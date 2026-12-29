"""Allocate sequence slots, not optimizer updates, to lengths and sources."""

import numpy as np

PATCH = 16  # Patch embedding and decoder grid.


def shapes(settings, steps, dp, rng):
    lo, hi = settings["frames"]
    pixels = rng.integers(settings["pixels"][0], settings["pixels"][1] + 1, size=steps)
    cost = (pixels + PATCH**2 - 1) // PATCH**2
    limit = settings["max_tokens_per_dp"] // cost
    if settings.get("max_batch_frames") is not None:
        limit = np.minimum(limit, settings["max_batch_frames"])
    lengths = np.arange(lo, hi + 1)
    totals = np.zeros(len(lengths), dtype=np.int64)
    batches = [[] for _ in lengths]
    # Most constrained rows first. Prefer longer clips on equal projected counts.
    for i in np.argsort(limit, kind="stable"):
        k = min(len(lengths), int(limit[i]) - lo + 1)
        if k <= 0:
            raise ValueError(f"Cannot fit {lo} frames at {pixels[i]} pixels")
        sizes = limit[i] // lengths[:k]
        projected = totals[:k] + dp * sizes
        j = k - 1 - int(projected[::-1].argmin())
        totals[j] = projected[j]
        batches[j].append((int(sizes[j]), int(pixels[i])))
    return batches, totals


def apportion(total, weights):
    real = total * weights / weights.sum()
    quotas = np.floor(real).astype(np.int64)
    quotas[np.argsort(quotas - real, kind="stable")[: total - quotas.sum()]] += 1
    return quotas


def balance(weights, totals, eligible):
    """IPF on the capacity prior, then a bipartite residual flow for integer margins."""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix

    target = apportion(totals.sum(), np.asarray(weights, dtype=float))
    col = np.flatnonzero(totals)
    rows = np.flatnonzero(target)
    a = eligible[np.ix_(rows, col)]
    x = np.sqrt(a / np.maximum(1, eligible[rows, :1]))
    r, c = target[rows], totals[col]
    if not x.any(axis=0).all() or not x.any(axis=1).all():
        raise ValueError(
            f"No eligible sequences for source rows {rows[~x.any(axis=1)]} or length offsets {col[~x.any(axis=0)]}"
        )
    for _ in range(2000):
        x *= (r / x.sum(axis=1))[:, None]
        x *= c / x.sum(axis=0)
        if np.max(np.abs(x.sum(axis=1) - r)) < 1e-7:
            break
    floor = np.floor(x).astype(np.int64)
    i, j = np.nonzero(a)
    edges = np.arange(len(i))
    incidence = coo_matrix(
        (np.ones(2 * len(i)), (np.r_[i, j + len(r)], np.tile(edges, 2))), shape=(len(r) + len(c), len(i))
    )
    residual = np.r_[r - floor.sum(axis=1), c - floor.sum(axis=0)]
    if residual.any():
        flow = linprog((floor - x)[i, j], A_eq=incidence, b_eq=residual, bounds=(0, 1), method="highs")
        if not flow.success:
            # A tight capacity cut can prevent IPF convergence. Solve the full transport problem.
            flow = linprog(-x[i, j], A_eq=incidence, b_eq=np.r_[r, c], method="highs")
            if not flow.success:
                raise ValueError(
                    "Infeasible source weights and length capacities. Reduce lengths or change weights."
                )
            floor.fill(0)
        floor[i, j] += np.rint(flow.x).astype(np.int64)
    result = np.zeros_like(eligible, dtype=np.int64)
    result[np.ix_(rows, col)] = floor
    if not (np.array_equal(result.sum(axis=1), target) and np.array_equal(result.sum(axis=0), totals)):
        raise ValueError("Integer allocation missed a margin")
    return result


def fit_batches(matrix, batches, eligible):
    """Round in whole per-DP batches, carrying debts into smaller batches."""
    result = np.zeros_like(matrix)
    debt = np.zeros(len(matrix), dtype=np.int64)
    remaining = matrix.sum(axis=1)
    # Smallest batches last. They absorb the residuals of indivisible short clips.
    for j in sorted(range(len(batches)), key=lambda j: -max((b for b, _ in batches[j]), default=0)):
        debt += matrix[:, j]
        for size, _ in sorted(batches[j], reverse=True):
            legal = eligible[:, j] > 0
            if (legal & (remaining >= size)).any():
                legal &= remaining >= size
            source = np.argmax(np.where(legal, debt, -np.inf))
            result[source, j] += size
            debt[source] -= size
            remaining[source] -= size
    if np.max(np.abs(debt)) > max(1, matrix.sum() * 0.001):
        return matrix
    return result
