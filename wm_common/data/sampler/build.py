"""Compile a deterministic plan for the public RGB-D sources."""

import argparse
from pathlib import Path

import numpy as np

from .config import load_config
from ..storage.index import scenes
from wm_common.data.sampling import SOURCES
from .balance import balance, fit_batches, shapes
from .prepare import capacities, prepare


def inputs(config, root, workers):
    settings = config["sampler"]
    weights = config["weights"]
    sources = [i for i, (name, _) in SOURCES.items() if name in weights]
    if len(sources) != len(weights):
        raise ValueError(f"Unknown dataset. Available sources: {[x[0] for x in SOURCES.values()]}")
    entries = {i: scenes(root, SOURCES[i][0]) for i in sources}
    caps = {i: capacities(i, entries[i]) for i in sources}
    lo, hi = settings["frames"]
    repeat = settings["max_repeat_fraction"]
    required = np.arange(lo, hi + 1) * (1 - repeat) - 1e-9
    dp = config["data_parallel_world_size"]
    rng = np.random.default_rng(config["seed"])
    batches, totals = shapes(settings, config["max_steps"], dp, rng)
    goals = np.array([dp * max((size for size, _ in group), default=0) for group in batches])
    eligible = []
    for i in sources:
        if not entries[i]:
            raise ValueError(f"No scenes for {SOURCES[i][0]}")
        order = np.argsort(caps[i])
        counts = np.array([int(x[1]) for x in entries[i]])[order]
        first = np.searchsorted(caps[i][order], required)
        available = np.r_[np.cumsum(counts[::-1])[::-1], 0][first]
        # At or beyond a single stream's full length every seed yields the
        # same foldback. Never allocate a whole DP group to that one clip.
        if dp > 1 and all(
            e[2] == 1 or (isinstance(e[2], dict) and e[2].get("pose_segments"))
            for e in entries[i]
        ):
            lengths = np.arange(lo, hi + 1)
            # Each shorter scene gives one foldback. Longer scenes also
            # supply one distinct contiguous clip per additional frame.
            capacities_sorted = caps[i][order]
            longer = np.searchsorted(capacities_sorted, lengths, side="right")
            suffix = np.r_[np.cumsum(capacities_sorted[::-1])[::-1], 0]
            clips = len(order) - first + suffix[longer] - lengths * (len(order) - longer)
            available[clips < goals] = 0
        eligible.append(available)
    # Allocate whole replica groups so a rare aspect ratio is not stranded
    # with fewer candidates than ranks. Compatible sources can still mix.
    matrix = balance([weights[SOURCES[i][0]] for i in sources], totals // dp, np.array(eligible))
    matrix = dp * fit_batches(matrix, batches, np.array(eligible))
    records = prepare(root, sources, entries, caps, matrix, lo, repeat, rng, workers, dp,
                      settings.get("matrixcity_max_repeat_fraction"))
    return batches, records, entries


def compile_plan(config, root, directory, workers=1):
    from .diagnostics import report, stats
    from .packing import pack
    from .plan import arrays, validate, write

    if directory.exists():
        raise FileExistsError(directory)
    batches, records, entries = inputs(config, root, workers)
    dp = config["data_parallel_world_size"]
    settings = config["sampler"]
    rng = np.random.default_rng([config["seed"], 2])

    def reserve(source, length, goal):
        caps = {source: capacities(source, entries[source])}
        extra, = prepare(root, [source], entries, caps, np.array([[max(16, 4 * goal)]]),
                         length, settings["max_repeat_fraction"], rng, 1, dp,
                         settings.get("matrixcity_max_repeat_fraction"))
        return extra

    rows = pack(config, batches, records, reserve=reserve)
    steps, samples = arrays(rows, config["data_parallel_world_size"])
    validate(config, steps, samples)
    diagnostics = stats(config, steps, samples)
    diagnostics["prepared_sequences"] = sum(map(len, records))
    diagnostics["reduced_steps"] = sum(len(row[4]) < row[5] for row in rows)
    fingerprint = write(directory, config, entries, steps, samples, diagnostics)
    report(directory / "report.html", diagnostics)
    return fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    config = load_config(args.config)
    if "sampler" not in config or args.workers < 1:
        parser.error("Use a public planning recipe and at least one worker")
    print(compile_plan(config, args.data_root, args.output, args.workers))


if __name__ == "__main__":
    main()
