"""Verify a bounded sample of every source in a compiled public plan on CPU."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..config import PRESETS
from ..sampler.config import load_config
from ..sampler.replay import read_plan
from ..scale import scale_aligned_batch
from .check import sample_ids
from wm_common.data.reader import H5Reader
from wm_common.data.sampling import SOURCES


def verify(config, root, plan_dir, per_source=1, full=False, *, config_path=None, model="delta3r"):
    if per_source < 1:
        raise ValueError("Expected positive sample count")
    frames = PRESETS[model].scale.frames
    steps, samples = read_plan(plan_dir, config, config_path=config_path)
    reader = H5Reader(root, config)
    resumed = H5Reader(root, config)
    rng = np.random.default_rng(config["seed"])
    result = {}
    for source, (name, _) in SOURCES.items():
        if name not in config["weights"]:
            continue
        indices = np.flatnonzero(samples["dataset_id"] == source)
        if not len(indices):
            raise ValueError(f"No planned samples for {name}. Extend the validation plan.")
        checked = 0
        for j in sample_ids(len(indices), per_source, rng):
            index = int(indices[j])
            step = int(steps["sample_start"].searchsorted(index, side="right")) - 1
            row = steps[step]
            slot = index - int(row["sample_start"])
            take = int(row["n"]) if full or frames == "all" else min(frames, int(row["n"]))
            args = (samples[index], row, step, slot, take)
            a = scale_aligned_batch(reader(*args), frames)
            b = scale_aligned_batch(resumed(*args), frames)
            for key, value in a.items():
                if torch.is_tensor(value):
                    if not torch.isfinite(value).all() or not torch.equal(value, b[key]):
                        raise ValueError(f"Invalid or unstable {key} at {name} {step}-{slot}")
                elif value != b[key]:
                    raise ValueError(f"Label mismatch at {name} {step}-{slot}")
            stop = take if frames == "all" else frames
            mask = a["valid_mask"][:, :stop]
            scale = a["pts3d"][:, :stop].norm(dim=-1)[mask].mean().item()
            if not np.isclose(scale, 1, atol=1e-5):
                raise ValueError(f"Invalid normalized scale at {name} {step}-{slot}")
            checked += take
        result[name] = {"planned": len(indices), "checked_frames": checked}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--per-source", type=int, default=1)
    parser.add_argument("--full-clips", action="store_true")
    parser.add_argument("--model", choices=sorted(PRESETS), default="delta3r",
                        help="Check the model's training normalization (WorldMirror 3 reads full clips)")
    args = parser.parse_args(argv)
    result = verify(load_config(args.config), args.root, args.plan, args.per_source, args.full_clips,
                    config_path=args.config, model=args.model)
    print(json.dumps(result, indent=2))
