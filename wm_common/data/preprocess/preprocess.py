"""Export augmented public H5 sequences as RGB-D clips."""

import argparse
from pathlib import Path

import numpy as np

from ..sampler.config import load_config
from wm_common.data.reader import H5Reader
from wm_common.data.sampling import SOURCES


def export_clip(reader, source, index, seed, frames, width, height, output):
    if frames < 2 or min(width, height) < 16 or width % 16 or height % 16:
        raise ValueError("Need at least two frames and positive dimensions divisible by 16")
    selection = {
        "dataset_id": source,
        "public_index": int(reader.index.offsets[source]) + index,
        "selection_seed": seed,
    }
    selected = reader.index.select(selection, frames)
    clip = reader.decode(selected, selection, {"width": width, "height": height}, frames)
    if not clip["valid_mask"][0, :8].any():
        raise ValueError("No usable depth in the normalization prefix")
    rgb = clip["img"][0].permute(0, 2, 3, 1).mul(255).round().byte()
    with output.open("xb") as f:
        np.savez(
            f,
            rgb=rgb.numpy(),
            depth_m=clip["depthmap"][0].numpy(),
            valid_mask=clip["valid_mask"][0].numpy(),
            K=clip["camera_intrs"][0].numpy(),
            c2w=clip["camera_poses"][0].numpy(),
        )


def main(argv=None):
    names = {name: i for i, (name, _) in SOURCES.items()}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("source", choices=names)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--frames", type=int, default=64)
    parser.add_argument("--size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"), required=True)
    args = parser.parse_args(argv)
    if args.start < 0 or args.count < 1 or args.seed < 0:
        parser.error("Use a positive count and nonnegative start and seed")
    source = names[args.source]
    # Preserve the original per-source permutation and bounds, including sparse IDs.
    presets = Path(__file__).parents[2] / "configs/data"
    weights = load_config(presets / "public_all.yaml")["weights"]
    if args.source not in weights:
        weights = load_config(presets / "temporal.yaml")["weights"]
    quotas = ["0"] * source + [str(weights[args.source])]
    reader = H5Reader(args.root, dict(seed=args.seed, datasets=quotas))
    args.output.mkdir(parents=True, exist_ok=True)
    for i in range(args.start, args.start + args.count):
        path = args.output / f"{args.source}-{i:07d}.npz"
        export_clip(reader, source, i, args.seed + i, args.frames, *args.size, path)
        print(path)


if __name__ == "__main__":
    main()
