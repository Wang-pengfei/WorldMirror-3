"""Inspect realized distributions, including whole-batch shuffle baselines."""

import html
import json

import numpy as np

from wm_common.data.sampling import SOURCES
from .balance import PATCH
from .order import interleave, metrics


def compare(counts, seeds=range(42, 47)):
    result = {"as_stored": metrics(counts)}
    for name in ("shuffle", "interleave"):
        values = []
        for seed in seeds:
            order = (
                np.random.default_rng(seed).permutation(len(counts))
                if name == "shuffle"
                else interleave(counts, seed)
            )
            values.append(metrics(counts[order]))
        result[name + "_median"] = {k: float(np.median([v[k] for v in values])) for k in values[0]}
    return result


def stats(config, steps, samples):
    dp = config["data_parallel_world_size"]
    b, n, w, h = (steps[k] for k in ("samples_per_dp", "n", "width", "height"))
    slots = b * dp
    token = w * h // PATCH**2
    ids = [i for i, (name, _) in SOURCES.items() if name in config["weights"]]
    names = [SOURCES[i][0] for i in ids]
    weights = np.asarray([config["weights"][name] for name in names], float)
    target = weights / weights.sum()
    counts = np.stack(
        [np.add.reduceat((samples["dataset_id"] == i).astype(int), steps["sample_start"]) for i in ids],
        axis=1,
    )
    if counts.sum() != len(samples):
        raise ValueError("Unexpected source")

    def fractions(cost):
        x = counts.T @ cost
        return (x / x.sum()).tolist()

    actual = fractions(np.ones(len(n)))
    error = float(np.max(np.abs(actual - target)) * 100)
    # A DP-sized remainder may be indivisible on short plans.
    if error > max(0.1, 100 * dp / len(samples)) + 1e-10:
        raise ValueError(
            f"Source quota error {error:.4f} pp after packing. Check AR compatibility, weights and DP size."
        )
    minimum, maximum = config["sampler"]["frames"]
    length_counts = np.bincount(n - minimum, slots, minlength=maximum - minimum + 1).astype(int)
    relative = np.repeat(w / h, slots) * samples["ref_height"] / samples["ref_width"]
    coverage = np.minimum(relative, 1 / relative)
    phys = np.unique(samples[["dataset_id", "scene_id", "frames_sha256"]])

    def histogram(keys):
        out = np.zeros((len(ids), int(keys.max()) + 1), dtype=int)
        np.add.at(out.T, keys, counts)
        return out.tolist()

    shapes, shape_ids = np.unique(np.stack((w, h), axis=1), axis=0, return_inverse=True)
    length_shape = np.zeros((len(length_counts), len(shapes)), dtype=int)
    np.add.at(length_shape, (n - minimum, shape_ids.ravel()), slots)
    window = max(1, len(n) // 100)
    time_counts = np.add.reduceat(counts, np.arange(0, len(n), window))
    return {
        "steps": len(n),
        "sequences": len(samples),
        "sources": names,
        "target": target.tolist(),
        "sequence_share": actual,
        "frame_share": fractions(n),
        "token_share": fractions(n * token),
        "step_share": fractions(1 / slots),
        "max_error_pp": error,
        "first_length": minimum,
        "length_counts": length_counts.tolist(),
        "max_tokens_per_dp": int((b * n * token).max()),
        "mean_token_utilization": float((b * n * token).mean() / config["sampler"]["max_tokens_per_dp"]),
        "min_crop_retention": float(coverage.min()),
        "mean_crop_retention": float(coverage.mean()),
        "repeated_frame_fraction": float(samples["repeated"].sum() / (n @ slots)),
        "repeated_sequences": len(samples) - len(phys),
        "ordering": compare(counts),
        "dimensions": shapes.tolist(),
        "source_length": histogram(n - minimum),
        "source_resolution": histogram(shape_ids.ravel()),
        "length_resolution": length_shape.tolist(),
        "window_steps": window,
        "source_time": (time_counts / time_counts.sum(axis=1, keepdims=True)).T.tolist(),
    }


def report(path, data):
    """Static, self-contained report with hover labels for every heatmap cell."""
    names = data["sources"]
    lengths = list(range(data["first_length"], data["first_length"] + len(data["length_counts"])))
    dims = [f"{w}×{h}" for w, h in data["dimensions"]]
    parts = [
        """<!doctype html><meta charset="utf-8"><title>Sampling audit</title>
<style>body{font:15px system-ui;margin:3%;color:#123}table{border-spacing:1px}th{text-align:left;white-space:nowrap}td{min-width:5px;height:9px}div{overflow:auto;max-height:60vh}pre{background:#eff5fa;padding:1em}</style>
<h1>Sampling audit</h1><p>Hover over a cell for exact values. Shading is relative to the largest cell in each row.</p>"""
    ]

    def chart(title, labels, columns, values):
        parts.append(f"<h2>{title}</h2><div><table>")
        for label, row in zip(labels, values):
            parts.append(f"<tr><th>{html.escape(str(label))}</th>")
            peak = max(row) or 1
            for col, x in zip(columns, row):
                parts.append(
                    f'<td title="{col} · {x:.5g}" style="background:rgba(0,105,142,{x / peak:.3f})"></td>'
                )
            parts.append("</tr>")
        parts.append("</table></div>")

    matrices = {
        "source_length",
        "source_resolution",
        "length_resolution",
        "source_time",
        "dimensions",
        "length_counts",
    }
    summary = {k: v for k, v in data.items() if k not in matrices}
    parts.append("<pre>" + html.escape(json.dumps(summary, indent=2)) + "</pre>")
    chart(
        "Source share by training window",
        names,
        np.arange(len(data["source_time"][0])) * data["window_steps"],
        data["source_time"],
    )
    chart(
        "Sequence counts by length",
        ["all", *names],
        lengths,
        [data["length_counts"], *data["source_length"]],
    )
    chart("Source × resolution", names, dims, data["source_resolution"])
    chart("Length × resolution", lengths, dims, data["length_resolution"])
    path.write_text("".join(parts))
