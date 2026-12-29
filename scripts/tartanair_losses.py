"""Summarize a single-GPU TartanAir training run by planned source."""
import argparse
import csv
import math
from pathlib import Path
import re
from statistics import mean, median

from wm_common.data.sampling import SOURCES
from wm_common.data.sampler.config import load_config
from wm_common.data.sampler.replay import read_plan


def losses(file):
    if file.suffix == ".csv":
        with file.open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row.get("train/loss"):
                    yield int(row["step"]), float(row["train/loss"])
    else:
        step = None
        with file.open() as stream:
            for line in stream:
                match = re.search(r"rank=0 step=(\d+) dataset=", line)
                if match:
                    step = int(match[1])
                match = re.search(r"rank=0 loss=(\S+)", line)
                if match and step is not None:
                    yield step, float(match[1])
                    step = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("log", type=Path, help="WorldMirror metrics.csv or Delta3R stdout")
    parser.add_argument("--steps", type=int, default=60, help="Expected updates from the start of the plan")
    args = parser.parse_args()
    config = load_config(args.run / "config.yaml")
    steps, samples = read_plan(args.run / "plan", config)
    groups = {"tartanair": [], "tartanair_v2": []}
    if len(steps) != 200 or len(samples) != len(steps):
        parser.error("Expected the 200-step TartanAir plan with one clip per step")
    total = []
    for i, (step, value) in enumerate(losses(args.log)):
        if i >= len(steps) or step != i or not math.isfinite(value):
            parser.error(f"Expected a finite loss for step {i}, got step {step} loss {value}")
        source = SOURCES[samples[i]["dataset_id"]][0]
        groups[source].append(value)
        total.append(value)
    window = 20 if args.steps == 200 else 10
    if any(len(v) < 2 * window or len(v) * 2 != args.steps or len(v) % window for v in groups.values()):
        parser.error("Expected a balanced run of 40–200 steps in multiples of 20 matching --steps")
    print(f"Overall loss (first and last 20 steps): {mean(total[:20]):.3f} → {mean(total[-20:]):.3f}")
    for source, values in groups.items():
        windows = [median(values[i:i + window]) for i in range(0, len(values), window)]
        print(source, f"median loss per {window} updates:", *(f"{x:.5g}" for x in windows))


if __name__ == "__main__":
    main()
