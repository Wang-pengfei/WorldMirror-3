"""Prepare a shared training run from a public sample, raw scenes or packed H5."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from ..sampler.config import load_config, plan_settings
from ..sampler.build import compile_plan
from .check import audit
from .convert import convert
from ..storage.index import scenes
from wm_common.data.sampling import SOURCES

NAMES = {name for name, _ in SOURCES.values()}
DEFAULTS = dict(
    frames=[64, 64], pixels=[36864, 36864], max_tokens_per_dp=9216,
    max_batch_frames=64, min_crop_retention=0.90, max_repeat_fraction=0.0,
)


def convert_inputs(source, scenes, base, destination):
    if not isinstance(scenes, list) or not scenes:
        raise ValueError(f"Provide a nonempty list of scenes for {source}")
    for i, entry in enumerate(scenes):
        options = {"path": entry} if isinstance(entry, str) else dict(entry)
        path = base / options.pop("path")
        if not path.exists():
            raise FileNotFoundError(path)
        if options.keys() - {"camera", "limit", "estimate_poses"}:
            raise ValueError(f"Unknown conversion options for {path}")
        if "camera" in options:
            options["camera"] = str(options["camera"])
        limit = options.pop("limit", None)
        if limit is not None and (type(limit) is not int or limit < 64):
            raise ValueError("Use at least 64 frames per scene")
        output = destination / f"{i}.h5"
        if source in ("tartanair", "tartanair_v2"):
            mode = "Easy" if source == "tartanair" else "easy"
            output = destination / path.parent.parent.name / mode / f"P{i:05d}.h5"
        print(f"Converting {source} {path}", flush=True)
        convert(source, path, output, limit, **options)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="New run directory, shared by all ranks")
    examples = parser.add_mutually_exclusive_group()
    examples.add_argument("--demo", action="store_true", help="Download BEHAVIOR-1K and A2D2")
    examples.add_argument("--tartanair", action="store_true", help="Download V1 and V2 training and validation clips")
    examples.add_argument("--config", type=Path, help="Sampling YAML with optional data.inputs")
    examples.add_argument("--recipe", choices=("temporal", "public_all", "public"),
                          help="Built-in packed sampling plan to use with --data-root")
    parser.add_argument("--data-root", type=Path, help="Reuse packed H5 under SOURCE/ directories")
    parser.add_argument("--replicas", "--world-size", dest="world_size", type=int,
                        help="Data replicas (total GPUs divided by SP × CP)")
    parser.add_argument("--plan-steps", type=int, help="Number of stored batch rows")
    parser.add_argument("--workers", type=int, default=1, help="CPU workers for plan compilation")
    args = parser.parse_args(argv)
    if (args.demo or args.tartanair) and (args.config or args.data_root):
        parser.error("Use a built-in example alone or supply your own data")
    if args.workers < 1 or (args.world_size is not None and args.world_size < 1):
        parser.error("Workers and world size must be positive")
    run = args.run.resolve()
    outputs = ["data", "plan", "config.yaml"]
    if args.recipe:
        args.config = Path(__file__).parents[2] / "configs/data" / f"{args.recipe}.yaml"
    if args.tartanair:
        if args.world_size not in (None, 1):
            parser.error("The TartanAir example requires one data replica. For multi-GPU runs set SP × CP to the total GPU count.")
        args.config = Path(__file__).parents[2] / "configs/data/tartanair.yaml"
        outputs.insert(0, "val")
    if any((run / key).exists() for key in outputs):
        parser.error("Use a new run directory. Reuse an earlier run with --data-root OLD_RUN/data")
    raw = yaml.safe_load(args.config.read_text()) if args.config else {}
    plan = plan_settings(raw)
    settings = raw.get("data", {})
    if not isinstance(settings, dict):
        parser.error("Expected a data mapping")
    inputs = settings.pop("inputs", {})
    if args.demo:
        inputs = {"behavior1k": [], "a2d2": []}
    if bool(inputs) == bool(args.data_root):
        parser.error("Choose --demo, --tartanair, a YAML with data.inputs, or --data-root")
    sources = inputs or {key: None for key in sorted(NAMES) if (args.data_root / key).is_dir()}
    weights = settings.setdefault("datasets", dict.fromkeys(sources, 1))
    missing = weights.keys() - sources.keys()
    if missing:
        parser.error("Missing source directories: " + ", ".join(sorted(missing)))
    if not weights or not set(weights) <= NAMES.intersection(sources) or (inputs and weights.keys() != inputs.keys()):
        parser.error("Each selected dataset must have a supported name and matching input")
    if "sampler" not in settings:
        settings["sampler"] = DEFAULTS.copy()
        if "matrixcity" in weights:
            settings["sampler"]["matrixcity_max_repeat_fraction"] = 0.90
    if args.plan_steps is not None:
        plan["steps"] = args.plan_steps
    if args.world_size is not None:
        plan["replicas"] = args.world_size
    plan.setdefault("steps", max(8, 2 * len(weights)))
    plan.setdefault("seed", 42)
    plan.setdefault("replicas", 1)
    raw = {"plan": plan, "data": settings}
    run.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=run) as tmp:
        stage = Path(tmp)
        config_path = stage / "config.yaml"
        config_path.write_text(yaml.safe_dump(raw, sort_keys=False))
        config = load_config(config_path)
        if args.demo:
            from .demo import download

            inputs = download(run / "raw")
        elif args.tartanair:
            from .tartan_demo import download, prepare_validation

            inputs = download(run / "raw")
            prepare_validation(inputs, stage / "val")
        prepare_data(stage / "data", inputs, weights, args, config)
        compile_plan(config, stage / "data", stage / "plan", args.workers)
        for key in outputs:
            (stage / key).rename(run / key)
    print(f"Ready for {config['data_parallel_world_size']} rank(s) in {run}")


def prepare_data(data, inputs, weights, args, config):
    data.mkdir()
    for key in weights:
        if inputs:
            convert_inputs(key, inputs[key], args.config.parent if args.config else Path.cwd(), data / key)
        else:
            (data / key).symlink_to((args.data_root / key).resolve(), target_is_directory=True)
        records = scenes(data if inputs else args.data_root, key)
        if not records or (inputs and len(records) != len(inputs[key])):
            raise ValueError(f"Need at least 64 frames per scene in {key}")
        (data / f"{key}.json").write_text(json.dumps(records, default=int))
        result = audit(data, key, 1, None if args.demo or args.tartanair else 3, config["seed"])
        if result["failed_files"]:
            raise ValueError(result["files"])
        print(f"{key}: {len(records)} scenes, {result['checked_frames']} frames checked", flush=True)


if __name__ == "__main__":
    main()
