"""Compare alignment recipes on identical Dense scenes and weights."""
import argparse
import json
import math
from pathlib import Path
from statistics import fmean

from wm_common.evaluation import canonical_recipe


# Public units match the shared Dense evaluator. Normalized ATE is already a percentage.
FIELDS = {
    "auc30": ("camera", "auc_30", 1),
    "ate_rms_pct": ("trajectory", "ate_normalized_by_gt_rms_radius", 1),
    "abs_rel": ("depth", "abs_rel", 1),
    "seconds": ("performance", "inference_seconds", 1),
    "peak_gib": ("performance", "peak_allocated_bytes", 2**30),
}


def load_run(folder):
    meta = json.loads((folder / "metadata.json").read_text())
    if meta.get("protocol", "shared-dense-v1") != "shared-dense-v1":
        raise ValueError(f"Expected shared Dense results in {folder}")
    rows = json.loads((folder / "scenes.json").read_text())
    if not rows or len(rows) != meta["scenes"] or not meta["checkpoint_sha256"]:
        raise ValueError(f"Incomplete Dense run in {folder}")
    meta["recipe"] = canonical_recipe(meta["recipe"])
    return meta, rows


def values(row):
    result = {}
    for name, (group, field, divisor) in FIELDS.items():
        value = (row.get(group) or {}).get(field)
        if value is not None and math.isfinite(value):
            result[name] = value / divisor
    return result


def compare(folders):
    runs = [load_run(folder) for folder in folders]
    meta, baseline = runs[0]
    recipes = [info["recipe"] for info, _ in runs]
    if len(set(recipes)) != len(recipes):
        raise ValueError("Use distinct recipes")
    backend = meta.get("backends", {}).get("backend", "native")
    for info, rows in runs:
        if info["checkpoint_sha256"] != meta["checkpoint_sha256"]:
            raise ValueError("Checkpoint mismatch")
        if info.get("backends", {}).get("backend", "native") != backend:
            raise ValueError("Backend mismatch")
        if rows.keys() != baseline.keys():
            raise ValueError("Scene set mismatch")
    scopes, scenes = {}, {}
    for key, first in sorted(baseline.items()):
        source = first["source_dataset"]
        if key != f"{source}/dense/{first['scene_id']}":
            raise ValueError(f"Expected Dense scene key, got {key}")
        for _, rows in runs:
            if any(rows[key][k] != first[k] for k in ("source_dataset", "scene_id", "num_frames", "tags")):
                raise ValueError(f"Scene metadata mismatch for {key}")
        scores = {info["recipe"]: values(rows[key]) for info, rows in runs}
        fields = scores[recipes[0]].keys()
        if "auc30" not in fields or any(v.keys() != fields for v in scores.values()):
            raise ValueError(f"Metric coverage mismatch for {key}")
        scenes[key] = scores
        if source != "oxford_spires":
            scopes.setdefault("spatialbench", []).append(key)
        scopes.setdefault(source, []).append(key)

    summary = {}
    for scope, keys in scopes.items():
        stats = {"scenes": len(keys), "frames": sum(baseline[k]["num_frames"] for k in keys)}
        for field in FIELDS:
            eligible = [k for k in keys if field in scenes[k][recipes[0]]]
            if eligible:
                stats[field] = {
                    "count": len(eligible),
                    "means": {r: fmean(scenes[k][r][field] for k in eligible) for r in recipes},
                }
        summary[scope] = stats
    return {"checkpoint_sha256": meta["checkpoint_sha256"], "summary": summary, "scenes": scenes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="Dense output directories")
    args = parser.parse_args()
    if len(args.runs) < 2:
        parser.error("Provide at least two Dense output directories")
    try:
        print(json.dumps(compare(args.runs), indent=2, allow_nan=False))
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
