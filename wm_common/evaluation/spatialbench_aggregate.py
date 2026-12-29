"""SpatialBench scene -> dataset -> macro-dataset aggregation.

The benchmark unit is a *dataset family*, not a scene. We therefore aggregate
in two explicit stages:

1. nanmean over scenes belonging to the same ``source_dataset``;
2. equal-weight nanmean over the resulting dataset-family means.

This avoids large datasets (more scenes) dominating the final SpatialBench
summary. Missing metrics are excluded rather than treated as zero.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, Mapping

import numpy as np

_METADATA_KEYS = {
    "scene_id",
    "source_dataset",
    "tags",
    "num_frames",
    "metric_status",
    "performance",
}


def flatten_result_metrics(result: Mapping) -> Dict[str, float]:
    """Flatten ``{group: {metric: scalar}}`` to ``group/metric``."""
    flat = {}
    for group, values in result.items():
        if group in _METADATA_KEYS or not isinstance(values, Mapping):
            continue
        for metric, value in values.items():
            if isinstance(value, (int, float, np.integer, np.floating)):
                flat[f"{group}/{metric}"] = float(value)
    return flat


def aggregate_scene_results(scene_results: Mapping[str, Mapping]):
    """Return ``(dataset_means, macro_mean, counts)``.

    ``scene_results`` may be keyed by arbitrary unique scene IDs. Every result
    must carry ``source_dataset``. Metrics are averaged NaN-safely.
    """
    grouped = defaultdict(list)
    for _scene_key, result in scene_results.items():
        source = str(result.get("source_dataset", ""))
        if not source:
            raise ValueError("scene result is missing source_dataset")
        grouped[source].append(flatten_result_metrics(result))

    dataset_means = {}
    scene_counts = {}
    for source in sorted(grouped):
        rows = grouped[source]
        scene_counts[source] = len(rows)
        metric_names = sorted({key for row in rows for key in row})
        means = {}
        for metric in metric_names:
            values = np.asarray([row.get(metric, np.nan) for row in rows], dtype=float)
            finite = values[np.isfinite(values)]
            means[metric] = float(np.mean(finite)) if finite.size else float("nan")
        dataset_means[source] = means

    all_metrics = sorted({key for row in dataset_means.values() for key in row})

    # Scene-weighted mean: every scene has equal weight, so source datasets
    # with more scenes contribute proportionally more.
    all_scene_rows = [row for rows in grouped.values() for row in rows]
    scene_weighted_mean = {}
    for metric in all_metrics:
        values = np.asarray(
            [row.get(metric, np.nan) for row in all_scene_rows], dtype=float
        )
        finite = values[np.isfinite(values)]
        scene_weighted_mean[metric] = (
            float(np.mean(finite)) if finite.size else float("nan")
        )

    # Dataset macro mean: each source dataset contributes exactly once,
    # regardless of how many scenes it contains.
    macro_mean = {}
    for metric in all_metrics:
        values = np.asarray(
            [dataset_means[source].get(metric, np.nan) for source in dataset_means],
            dtype=float,
        )
        finite = values[np.isfinite(values)]
        macro_mean[metric] = float(np.mean(finite)) if finite.size else float("nan")
    return dataset_means, scene_weighted_mean, macro_mean, scene_counts


def aggregate_scene_median(scene_results: Mapping[str, Mapping]):
    """Return the NaN-safe median of every numeric metric across scenes.

    Each metric is reduced independently over the scenes where that metric is
    finite.  This mirrors the missing-metric semantics of
    :func:`aggregate_scene_results` while providing an outlier-robust summary,
    especially for pose metrics such as ATE, ATE/Path, RPE, and camera AUC.
    """
    rows = [flatten_result_metrics(result) for result in scene_results.values()]
    metric_names = sorted({key for row in rows for key in row})
    medians = {}
    for metric in metric_names:
        values = np.asarray([row.get(metric, np.nan) for row in rows], dtype=float)
        finite = values[np.isfinite(values)]
        medians[metric] = float(np.median(finite)) if finite.size else float("nan")
    return medians


def merge_scene_result_files(paths: Iterable[str | Path]) -> Dict[str, Mapping]:
    merged = {}
    for path in paths:
        path = Path(path)
        with path.open() as handle:
            payload = json.load(handle)
        for scene_id, result in payload.items():
            source = str(result.get("source_dataset", "unknown"))
            density = str(result.get("tags", {}).get("view_density", ""))
            key = f"{source}/{density}/{scene_id}"
            if key in merged:
                raise ValueError(f"duplicate SpatialBench scene result: {key}")
            merged[key] = result
    return merged


# Compact presentation columns for the unified main table. Full metric dicts
# still exist in memory; only redundant display columns are omitted.
_DISPLAY_METRICS = {
    "depth": [
        ("depth/abs_rel", "AbsRel"),
        ("depth/rmse", "RMSE"),
        ("depth/delta_1.25", "Delta1.25"),
        ("tgm/tgm", "TGM"),
    ],
    "pose": [
        ("camera/racc_3", "RAcc3"),
        ("camera/racc_5", "RAcc5"),
        ("camera/tacc_3", "TAcc3"),
        ("camera/tacc_5", "TAcc5"),
        ("camera/auc_3", "AUC3"),
        ("camera/auc_5", "AUC5"),
        ("camera/auc_15", "AUC15"),
        ("camera/auc_30", "AUC30"),
        ("trajectory/ate", "ATE"),
        ("trajectory/ate_normalized_by_gt_rms_radius", "ATE/RMSRadius (%)"),
        ("trajectory/ate_normalized_by_path_length", "ATE/Path"),
        ("trajectory/rpe_t", "RPE_t"),
        ("trajectory/rpe_r", "RPE_r"),
    ],
    "pointmap": [
        ("pointcloud_pred_pose/f_score", "PC_FScore"),
        ("pointcloud_pred_pose/overall", "PC_Overall"),
        ("pointcloud_pred_pose/acc", "PC_Acc"),
        ("pointcloud_pred_pose/comp", "PC_Comp"),
    ],
}


def _select_display_metrics(all_metrics, stem):
    task = next((name for name in ("depth", "pose", "pointmap") if name in stem), None)
    if task is None:
        # all-task table: concatenate compact groups and keep only present keys.
        pairs = (
            _DISPLAY_METRICS["depth"]
            + _DISPLAY_METRICS["pose"]
            + _DISPLAY_METRICS["pointmap"]
        )
    else:
        pairs = _DISPLAY_METRICS[task]
    present = set(all_metrics)
    selected = [(key, label) for key, label in pairs if key in present]
    # Unknown future metric groups are retained only when no known compact
    # column was found, preventing accidental empty tables.
    return selected or [(key, key) for key in sorted(all_metrics)]


WORKDOC_OVERALL_METRICS = (
    ("AUC@5", "camera/auc_5"),
    ("ATE", "trajectory/ate"),
    ("ATE/RMSRadius (%)", "trajectory/ate_normalized_by_gt_rms_radius"),
    ("Delta1.25", "depth/delta_1.25"),
    ("AbsRel", "depth/abs_rel"),
    ("FScore", "pointcloud_pred_pose/f_score"),
    ("Chamfer Dist", "pointcloud_pred_pose/overall"),
)

# Stable paper/work-document order. Each subgroup contributes AUC@5 then AbsRel.
WORKDOC_TAG_LAYOUT = (
    ("data_type", "DataType", ("real", "simulation")),
    ("environment", "Environment", ("indoor", "outdoor")),
    ("dynamics", "Dynamics", ("dynamic", "static")),
    ("view_type", "ViewType", ("egoview", "wrist", "normal")),
)


def _workdoc_value(value, digits=4):
    """Format a metric for copy/paste; missing or non-finite values are n/a."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "n/a"
    return f"{value:.{digits}f}" if np.isfinite(value) else "n/a"


def _workdoc_metric_columns():
    columns = [label for label, _ in WORKDOC_OVERALL_METRICS]
    for _axis, axis_label, values in WORKDOC_TAG_LAYOUT:
        for value in values:
            value_label = value.replace("_", " ").title().replace(" ", "")
            columns.extend(
                (
                    f"{axis_label}-{value_label}-AUC@5",
                    f"{axis_label}-{value_label}-AbsRel",
                )
            )
    return columns


def _subset_scene_results(scene_results, source=None, axis=None, value=None):
    subset = {}
    for key, result in scene_results.items():
        if source is not None and str(result.get("source_dataset", "")) != source:
            continue
        if (
            axis is not None
            and str(result.get("tags", {}).get(axis, "unknown")) != value
        ):
            continue
        subset[key] = result
    return subset


def _workdoc_metrics_for_subset(subset, aggregation):
    """Return flattened metrics under scene, median, or macro weighting."""
    if not subset:
        return {}
    dataset_means, scene_mean, macro_mean, _counts = aggregate_scene_results(subset)
    if aggregation == "scene":
        return scene_mean
    if aggregation == "median":
        return aggregate_scene_median(subset)
    if aggregation == "macro":
        return macro_mean
    if aggregation == "dataset":
        # A dataset row always contains exactly one source dataset.
        return next(iter(dataset_means.values())) if dataset_means else {}
    raise ValueError(f"unknown workdoc aggregation: {aggregation}")


def _build_workdoc_row(scene_results, *, source, aggregation, row_label, digits):
    base_subset = _subset_scene_results(scene_results, source=source)
    base_metrics = _workdoc_metrics_for_subset(base_subset, aggregation)
    row = {}
    for label, metric in WORKDOC_OVERALL_METRICS:
        row[label] = _workdoc_value(base_metrics.get(metric), digits)

    for axis, axis_label, values in WORKDOC_TAG_LAYOUT:
        for value in values:
            subgroup = _subset_scene_results(
                scene_results,
                source=source,
                axis=axis,
                value=value,
            )
            subgroup_metrics = _workdoc_metrics_for_subset(subgroup, aggregation)
            value_label = value.replace("_", " ").title().replace(" ", "")
            row[f"{axis_label}-{value_label}-AUC@5"] = _workdoc_value(
                subgroup_metrics.get("camera/auc_5"), digits
            )
            row[f"{axis_label}-{value_label}-AbsRel"] = _workdoc_value(
                subgroup_metrics.get("depth/abs_rel"), digits
            )

    # Metadata intentionally comes last so the requested metric columns remain
    # the left-most contiguous block when pasted into a work document.
    row["Aggregation"] = row_label
    row["Dataset"] = source if source is not None else "ALL"
    row["NumScenes"] = len(base_subset)
    return row


def write_workdoc_summary(
    scene_results, output_dir, stem="spatialbench_summary", digits=4
):
    """Write a copy/paste-friendly wide table.

    Rows are SCENE_WEIGHTED_MEAN, SCENE_MEDIAN, MACRO_DATASET_MEAN, then one row
    per source dataset. Dataset rows use scene means within that dataset.
    Metrics that do not apply (for example point cloud on a non-whitelisted
    dataset) are n/a.
    """
    output_dir = Path(output_dir)
    rows = []
    sources = sorted(
        {
            str(result.get("source_dataset", ""))
            for result in scene_results.values()
            if result.get("source_dataset")
        }
    )
    for source in sources:
        rows.append(
            _build_workdoc_row(
                scene_results,
                source=source,
                aggregation="dataset",
                row_label="DATASET_SCENE_MEAN",
                digits=digits,
            )
        )
    # Keep the ALL rows at the bottom for convenient document pasting.
    rows.extend(
        (
            _build_workdoc_row(
                scene_results,
                source=None,
                aggregation="scene",
                row_label="SCENE_WEIGHTED_MEAN",
                digits=digits,
            ),
            _build_workdoc_row(
                scene_results,
                source=None,
                aggregation="median",
                row_label="SCENE_MEDIAN",
                digits=digits,
            ),
            _build_workdoc_row(
                scene_results,
                source=None,
                aggregation="macro",
                row_label="MACRO_DATASET_MEAN",
                digits=digits,
            ),
        )
    )

    path = output_dir / f"{stem}_workdoc.csv"
    fieldnames = ["Dataset", "NumScenes", "Aggregation", *_workdoc_metric_columns()]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_aggregate_outputs(scene_results, output_dir, stem="spatialbench_summary"):
    """Write one unified main CSV; return ``(None, csv_path)``.

    Rows: each source dataset, SCENE_WEIGHTED_MEAN, SCENE_MEDIAN,
    MACRO_DATASET_MEAN.
    Columns: compact, non-redundant task metrics.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_means, scene_weighted_mean, macro_mean, counts = aggregate_scene_results(
        scene_results
    )
    scene_median = aggregate_scene_median(scene_results)
    all_metrics = sorted({key for row in dataset_means.values() for key in row})
    columns = _select_display_metrics(all_metrics, stem)

    csv_path = output_dir / f"{stem}.csv"
    fieldnames = ["dataset", "num_scenes", *[label for _, label in columns]]
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for source in sorted(dataset_means):
            writer.writerow(
                {
                    "dataset": source,
                    "num_scenes": counts[source],
                    **{
                        label: dataset_means[source].get(key, float("nan"))
                        for key, label in columns
                    },
                }
            )
        for row_name, values in (
            ("SCENE_WEIGHTED_MEAN", scene_weighted_mean),
            ("SCENE_MEDIAN", scene_median),
            ("MACRO_DATASET_MEAN", macro_mean),
        ):
            writer.writerow(
                {
                    "dataset": row_name,
                    "num_scenes": sum(counts.values()),
                    **{label: values.get(key, float("nan")) for key, label in columns},
                }
            )
    write_native_tag_tables(scene_results, output_dir, stem=stem)
    write_workdoc_summary(scene_results, output_dir, stem=stem)
    return None, csv_path


NATIVE_TAG_AXES = ("data_type", "environment", "dynamics", "view_type")


def aggregate_by_native_tag(scene_results: Mapping[str, Mapping], axis: str):
    """Aggregate one native scene-tag axis with three weighting schemes.

    Returns ``{tag_value: {scene_weighted_mean, scene_median, dataset_macro_mean,
    num_scenes, num_datasets, member_datasets}}``.
    """
    if axis not in NATIVE_TAG_AXES:
        raise ValueError(f"unsupported native tag axis {axis!r}")
    grouped = defaultdict(dict)
    for scene_key, result in scene_results.items():
        value = str(result.get("tags", {}).get(axis, "unknown"))
        grouped[value][scene_key] = result

    output = {}
    for value in sorted(grouped):
        subset = grouped[value]
        dataset_means, scene_mean, macro_mean, counts = aggregate_scene_results(subset)
        output[value] = {
            "scene_weighted_mean": scene_mean,
            "scene_median": aggregate_scene_median(subset),
            "dataset_macro_mean": macro_mean,
            "num_scenes": len(subset),
            "num_datasets": len(dataset_means),
            "member_datasets": sorted(dataset_means),
            "dataset_scene_counts": counts,
        }
    return output


def write_native_tag_tables(scene_results, output_dir, stem="spatialbench_summary"):
    """Write one compact CSV per native tag axis; return all paths."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Use the same compact metric columns as the main task table.
    all_metrics = sorted(
        {
            key
            for result in scene_results.values()
            for key in flatten_result_metrics(result)
        }
    )
    columns = _select_display_metrics(all_metrics, stem)
    paths = []
    for axis in NATIVE_TAG_AXES:
        groups = aggregate_by_native_tag(scene_results, axis)
        path = output_dir / f"{stem}_by_{axis}.csv"
        fieldnames = [
            axis,
            "aggregation",
            "num_datasets",
            "num_scenes",
            "member_datasets",
            *[label for _, label in columns],
        ]
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for value, payload in groups.items():
                members = ",".join(payload["member_datasets"])
                for aggregation, metric_key in (
                    ("SCENE_WEIGHTED_MEAN", "scene_weighted_mean"),
                    ("SCENE_MEDIAN", "scene_median"),
                    ("DATASET_MACRO_MEAN", "dataset_macro_mean"),
                ):
                    values = payload[metric_key]
                    writer.writerow(
                        {
                            axis: value,
                            "aggregation": aggregation,
                            "num_datasets": payload["num_datasets"],
                            "num_scenes": payload["num_scenes"],
                            "member_datasets": members,
                            **{
                                label: values.get(key, float("nan"))
                                for key, label in columns
                            },
                        }
                    )
        paths.append(path)
    return paths
