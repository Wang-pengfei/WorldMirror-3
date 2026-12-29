"""Public fixed-width plan. Paths never enter the manifest."""

import hashlib
import json

import numpy as np

from wm_common.data.digest import index_digest

from .config import digest
from .balance import PATCH

VERSION = "public-rgbd-v4"


def sampling_digest(config):
    # max_steps here is the number of stored rows, independent of either
    # Trainer's stopping step and the optimizer's schedule horizon.
    return digest({key: config[key] for key in (
        "max_steps", "seed", "data_parallel_world_size", "weights", "sampler"
    )})

STEP = np.dtype(
    [(k, "<i8") for k in ("sample_start", "samples_per_dp", "n", "width", "height", "target_pixels")]
)
SAMPLE = np.dtype(
    [(k, "<i8") for k in ("dataset_id", "scene_id", "start", "selection_seed", "repeated")]
    + [
        ("frames_sha256", "S64"),
        ("ref_width", "<i8"),
        ("ref_height", "<i8"),
        ("selection_digest", "S64"),
    ]
)


def arrays(rows, dp):
    steps = np.empty(len(rows), STEP)
    samples = []
    for i, (n, w, h, pixels, chosen, _) in enumerate(rows):
        steps[i] = (len(samples), len(chosen) // dp, n, w, h, pixels)
        samples.extend(tuple(x) for x in chosen)
    return steps, np.array(samples, dtype=SAMPLE)


def validate(config, steps, samples):
    s = config["sampler"]
    dp = config["data_parallel_world_size"]
    b, n, w, h, p = (steps[k] for k in STEP.names[1:])
    if (
        len(steps) != config["max_steps"]
        or np.any(b < 1)
        or not np.array_equal(np.diff(np.r_[steps["sample_start"], len(samples)]), b * dp)
        or steps[0]["sample_start"] != 0
    ):
        raise ValueError("Invalid batch offsets")
    if (
        np.any((w <= 0) | (h <= 0) | (w % PATCH != 0) | (h % PATCH != 0) | (w * h > p))
        or np.any(
            (n < s["frames"][0]) | (n > s["frames"][1]) | (p < s["pixels"][0]) | (p > s["pixels"][1])
        )
        or np.any(b * n * (w // PATCH) * (h // PATCH) > s["max_tokens_per_dp"])
        or (s.get("max_batch_frames") is not None and np.any(b * n > s["max_batch_frames"]))
    ):
        raise ValueError("Invalid shape or budget")
    limits = np.where(samples["dataset_id"] == 11,
                      s.get("matrixcity_max_repeat_fraction", s["max_repeat_fraction"]),
                      s["max_repeat_fraction"])
    if np.any(samples["repeated"] > np.repeat(n, b * dp) * limits + 1e-9):
        raise ValueError("Repeat limit exceeded")
    if np.any(samples["ref_width"] < 1) or np.any(samples["ref_height"] < 1):
        raise ValueError("Invalid raw image dimensions")
    relative = np.repeat(w / h, b * dp) * samples["ref_height"] / samples["ref_width"]
    if np.any(np.minimum(relative, 1 / relative) < s["min_crop_retention"] - 1e-9):
        raise ValueError("Raw aspect ratio retention violated")
    for start, count in zip(steps["sample_start"], b * dp):
        if count > 1:
            group = samples[start : start + count]
            if len(set(zip(group["dataset_id"], group["scene_id"], group["frames_sha256"]))) != count:
                raise ValueError(f"Duplicate sequence at offset {start}")


def write(directory, config, entries, steps, samples, stats):
    directory.mkdir(parents=True, exist_ok=False)
    sha = hashlib.sha256()
    with (directory / "packed_plan.bin").open("xb") as f:
        for table in (steps, samples):
            sha.update(table)
            f.write(table)
    manifest = {
        "version": VERSION,
        "sampling": sampling_digest(config),
        "steps": len(steps),
        "samples": len(samples),
        "packed_sha256": sha.hexdigest(),
        "indices": {str(k): index_digest(v) for k, v in entries.items()},
    }
    manifest["fingerprint"] = digest(manifest)
    (directory / "statistics.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest["fingerprint"]


def read_public(directory, config, manifest):
    fingerprint = manifest.pop("fingerprint")
    recipe = {k: v for k, v in config.items() if k not in ("plan_fingerprint", "index_digests")}
    if manifest["version"] == "public-rgbd-v1":
        # The v1 fingerprint covered the full original recipe. Keep that
        # integrity check for existing plans and their saved cursors.
        matches = manifest["recipe"] == digest(recipe)
    else:
        matches = (
            manifest["version"] in ("public-rgbd-v2", "public-rgbd-v3", VERSION)
            and manifest["sampling"] == sampling_digest(config)
        )
    if (
        not matches
        or manifest["steps"] != config["max_steps"]
        or digest(manifest) != fingerprint
    ):
        raise ValueError("Wrong public plan or recipe")
    path = directory / "packed_plan.bin"
    offset = STEP.itemsize * manifest["steps"]
    with path.open("rb") as f:
        if (
            path.stat().st_size != offset + SAMPLE.itemsize * manifest["samples"]
            or hashlib.file_digest(f, "sha256").hexdigest() != manifest["packed_sha256"]
        ):
            raise ValueError("Corrupt public plan")
    steps = np.memmap(path, dtype=STEP, mode="r", shape=(manifest["steps"],))
    samples = np.memmap(path, dtype=SAMPLE, mode="r", offset=offset, shape=(manifest["samples"],))
    validate(config, steps, samples)
    config.update(plan_fingerprint=fingerprint, index_digests=manifest["indices"])
    config["native_frames"] = manifest["version"] in ("public-rgbd-v3", VERSION)
    config["sparse_resize"] = manifest["version"] == VERSION
    return steps, samples
