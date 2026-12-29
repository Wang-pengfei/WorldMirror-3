"""Evaluate SpatialBench Dense, Oxford Spires or both. See docs/en/evaluation-data.md for setup."""

import argparse
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import random
from time import perf_counter
from datetime import timedelta

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")
os.environ.setdefault("BENCHMARK_PC_WORKERS", "4")
os.environ.setdefault("SB_PC_RGB_STAGING", "uint8")

from PIL import Image
import numpy as np
import torch
from torch.utils.data import ConcatDataset
from wm_common.evaluation import canonical_mode, canonical_recipe, recipe_argument
from wm_common.evaluation.suite import required_metrics, scene_manifest
from wm_common.evaluation.bridge import (
    _extract_sb_scene_from_batched_inputs,
    extract_predictions,
)
from wm_common.evaluation.data.eval.facade import SpatialBench_All_DatasetViz
from wm_common.evaluation.data.oxford import OxfordSpiresSpatialBenchDense
from wm_common.evaluation.spatialbench_eval import evaluate_spatialbench_scene
from wm_common.evaluation.motion_direction import direction_metrics_numpy
from wm_common.evaluation.spatialbench_aggregate import write_aggregate_outputs

FAMILIES = [
    "droid",
    "tum",
    "nrgbd",
    "7scenes",
    "adt",
    "rlbench",
    "robotwin",
    "robolab",
    "tanks_and_temples",
    "vkitti",
    "waymo",
    "ropedia",
    "omniworld",
    "scannetpp",
    "kitti_odometry",
]
RECIPES = {
    "kv": ("delta3r", "kv"),
    "vo": ("delta3r", "vo"),
    "v0_kv": ("delta3r_v0", "kv"),
    "legacy_kv": ("delta3r_legacy", "kv"),
}


def select_scenes(spatialbench, oxford, scene=None, *, list_all=False):
    if not list_all and not spatialbench and not oxford:
        raise ValueError("Provide --spatialbench, --oxford or both.")
    selected = {}
    for key, row in scene_manifest().items():
        source = row["source_dataset"]
        if scene is not None and scene != f"{source}/{row['scene_id']}":
            continue
        root = oxford if source == "oxford_spires" else spatialbench
        if list_all or root is not None:
            selected[key] = row
    if scene is not None and len(selected) != 1:
        raise ValueError(f"Unknown scene or missing dataset root for {scene!r}. Use source/scene_id.")
    return selected


def datasets(spatialbench, oxford, reference):
    sources = {row["source_dataset"] for row in reference.values()}
    scene_id = next(iter(reference.values()))["scene_id"] if len(reference) == 1 else None
    parts = []
    families = [name for name in FAMILIES if name in sources]
    if families:
        parts.append(SpatialBench_All_DatasetViz(
            source_dataset=families,
            ROOT=str(spatialbench),
            test_id=scene_id,
            pointcloud_mesh_root=str(spatialbench / "pointcloud"),
            density="dense",
            force_resolution={"width": 512, "align": 16},
            patch_size=16,
            depth2normal=False,
        ))
    if "oxford_spires" in sources:
        parts.append(OxfordSpiresSpatialBenchDense(
            ROOT=str(oxford),
            seq_names=sorted(row["scene_id"] for row in reference.values()
                             if row["source_dataset"] == "oxford_spires"),
            target_width=512,
            patch_size=16,
            kf_every=12,
            density="dense",
            depth2normal=False,
        ))
    dataset = ConcatDataset(parts)
    if len(dataset) != len(reference):
        raise ValueError(f"Expected {len(reference)} scenes, found {len(dataset)}")
    return dataset


def compose(views):
    # The metric bridge reads only these native fields; no training geometry.
    tensor_keys = {
        "img",
        "depthmap",
        "camera_intrs",
        "sb_gt_c2w",
        "sb_valid_mask",
        "sb_sky_mask",
    }
    result = {}
    for key in views[0]:
        if key in tensor_keys:
            result[key] = torch.stack(
                [torch.as_tensor(view[key]) for view in views]
            ).unsqueeze(0)
        elif key.startswith("sb_") or key == "dataset":
            result[key] = [view[key] for view in views]
    return result


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def check_metric_coverage(key, reference, metrics):
    """Require only the metric groups available for this benchmark scene."""
    missing = [g for g in required_metrics(reference["source_dataset"]) if not metrics.get(g)]
    if missing:
        raise ValueError(
            f"Incomplete metrics for {key}: missing {', '.join(missing)}. "
            f"Check the worker logs and scene data. Status: {metrics.get('metric_status')}"
        )


def read_scene(dataset, index, reference):
    views = dataset[index]
    if not views:
        raise ValueError(f"No frames at dataset index {index}")
    first = views[0]
    key = f"{first['sb_source_dataset']}/dense/{first['sb_scene_id']}"
    if key not in reference or len(views) != reference[key]["num_frames"]:
        raise ValueError(f"Scene/frame mismatch: {key} ({len(views)} frames)")
    mesh = first["sb_gt_mesh_path"]
    if "pointcloud_gt_pose" in required_metrics(reference[key]["source_dataset"]) and (not mesh or not Path(mesh).is_file()):
        raise ValueError(f"Missing point cloud for {key}. Extract pointcloud.tar.")
    return key, views


def check_oxford_revision(root):
    # Oxford later changed cam0 white balance for this sequence. Hash decoded
    # pixels so different PNG compression settings do not affect the check.
    image = root / "christ-church-05/images/000000.png"
    with Image.open(image) as frame:
        digest = sha256(frame.convert("RGB").tobytes()).hexdigest()
    if digest != "dbc2a13179e82f0051d2b721a0fbfe5a7d13abf0f55a412a3d19a84f789f0bb2":
        raise ValueError(
            f"{image} differs from the reference. Check the Oxford revision and "
            "preprocessing in docs/en/evaluation-data.md (cam0 white balance changed)."
        )


def check_data(dataset, reference):
    """Decode the actual benchmark inputs, one scene at a time, on CPU."""
    seen = set()
    for index in range(len(dataset)):
        try:
            key, views = read_scene(dataset, index, reference)
        except Exception as exc:
            raise ValueError(f"Failed to read scene {index + 1}: {exc}") from exc
        print(f"{index + 1}/{len(dataset)} {key} ({len(views)} frames)", flush=True)
        seen.add(key)
        del views
    if seen != reference.keys():
        raise ValueError(f"Missing scenes: {sorted(reference.keys() - seen)}")
    print(f"Checked {len(seen)} scenes, {sum(r['num_frames'] for r in reference.values())} frames.")


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def resume_results(output, reference):
    """Keep a durable snapshot before reassigning unfinished scenes to workers."""
    completed = {}
    for path in [output / "completed.json", *sorted(output.glob("rank_*/scenes.json"))]:
        if not path.is_file():
            continue
        for key, row in json.loads(path.read_text()).items():
            if key not in reference or row.get("num_frames") != reference[key]["num_frames"]:
                raise ValueError(f"Resume scene/frame mismatch: {key}")
            try:
                check_metric_coverage(key, reference[key], row)
            except ValueError:
                continue  # A worker can stop after saving an incomplete scene.
            completed[key] = row
    save_json(output / "completed.json", completed)
    return completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("delta3r", "worldmirror3"), required=True)
    parser.add_argument("--recipe", help="Delta3R: kv (default) or vo. WorldMirror 3: direct or vo (default).")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--list-scenes", action="store_true", help="List scene names and frame counts")
    action.add_argument("--check-data", action="store_true", help="Decode all selected inputs on CPU")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--checkpoint", type=Path, help="Official release checkpoint")
    weights.add_argument("--custom-checkpoint", type=Path, help="Delta3R state dict (weights only)")
    parser.add_argument("--resume", action="store_true", help="Continue an interrupted run with the same options")
    parser.add_argument("--spatialbench", type=Path, help="Root containing dense/ and pointcloud/")
    parser.add_argument("--oxford", type=Path, help="Parent of the processed sequence folders")
    parser.add_argument("--output", type=Path, help="New directory for results")
    parser.add_argument("--scene", help="Run one source/scene_id, e.g. oxford_spires/christ-church-02")
    args = parser.parse_args()
    wm3 = args.model == "worldmirror3"
    if wm3:
        from worldmirror3.runtime.dense import DensePipeline
        recipes, default = DensePipeline.recipes, "vo"
    else:
        recipes, default = RECIPES, "kv"
        args.recipe = recipe_argument(args.recipe)
    if args.recipe is None:
        args.recipe = default
    if args.recipe not in recipes:
        parser.error(f"Choose a recipe for {args.model} from {', '.join(recipes)}")
    if wm3 and args.custom_checkpoint:
        parser.error("Use --checkpoint for WorldMirror 3")
    if not (args.list_scenes or args.check_data):
        if not args.output:
            parser.error("Evaluation requires --output")
        if not wm3 and args.recipe not in ("kv", "vo") and not args.checkpoint:
            parser.error("Historical recipes require --checkpoint")
        if args.custom_checkpoint and args.recipe not in ("kv", "vo"):
            parser.error("--custom-checkpoint requires kv or vo")
    try:
        reference = select_scenes(
            args.spatialbench, args.oxford, args.scene,
            list_all=args.list_scenes and not (args.spatialbench or args.oxford),
        )
        if args.list_scenes:
            for row in reference.values():
                print(f"{row['source_dataset']}/{row['scene_id']}\t{row['num_frames']}")
            return
        dataset = datasets(args.spatialbench, args.oxford, reference)
        if args.check_data:
            if "oxford_spires/dense/christ-church-05" in reference:
                check_oxford_revision(args.oxford)
            return check_data(dataset, reference)
        if any("pointcloud_gt_pose" in required_metrics(row["source_dataset"]) for row in reference.values()):
            from wm_common.evaluation import check_open3d

            check_open3d()
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        torch.distributed.init_process_group("gloo", timeout=timedelta(hours=12))
    device = f"cuda:{local_rank}"
    if wm3:
        mode = args.recipe
        pipeline = DensePipeline(args.checkpoint, device)
    else:
        from delta3r.pipeline import Delta3RPipeline
        variant, mode = RECIPES[args.recipe]
        pipeline = Delta3RPipeline(
            args.custom_checkpoint or args.checkpoint, variant, device=device,
            custom=args.custom_checkpoint is not None
        )
    selected_backend = pipeline.metadata["backends"]["backend"]
    if world > 1:
        backends = [None] * world
        torch.distributed.all_gather_object(backends, selected_backend)
        if len(set(backends)) != 1:
            raise ValueError("Select the same acceleration backend on every evaluation rank")
    previous = {}
    if rank == 0:
        manifest = args.output / "run.json"
        settings = {
            "recipe": args.recipe, "checkpoint_sha256": pipeline.metadata["checkpoint_sha256"],
            "custom": bool(args.custom_checkpoint), "world_size": world,
            "spatialbench": str(args.spatialbench.resolve()) if args.spatialbench else None,
            "oxford": str(args.oxford.resolve()) if args.oxford else None,
            "scene": args.scene,
        }
        settings["backend"] = selected_backend
        if args.resume:
            original = json.loads(manifest.read_text()) if manifest.is_file() else {}
            original["world_size"] = world
            if wm3:
                original["recipe"] = canonical_mode(original.get("recipe"))
                original.setdefault("backend", selected_backend)
            else:
                original["recipe"] = canonical_recipe(original.get("recipe"))
                # Before portable kernels were available, every run used native.
                original.setdefault("backend", "native")
            if original != settings:
                raise ValueError("Resume needs the original recipe, backend, weights, roots and scene")
            previous = resume_results(args.output, reference)
            print(f"Resume reusing {len(previous)} completed scenes", flush=True)
        else:
            args.output.mkdir(parents=True, exist_ok=False)
            save_json(manifest, settings)
    if world > 1:
        torch.distributed.barrier()
    rank_output = args.output / f"rank_{rank}"
    rank_output.mkdir(exist_ok=args.resume)
    partial = rank_output / "scenes.json"
    results = {}
    indices = range(len(dataset))
    if args.resume:
        if rank:
            previous = json.loads((args.output / "completed.json").read_text())
        keys = [key for part in dataset.datasets for key in part.scene_keys()]
        if len(keys) != len(reference) or set(keys) != reference.keys():
            raise ValueError("Resume dataset differs from the expected scene list")
        indices = [i for i, key in enumerate(keys) if key not in previous]
    indices = indices[rank::world]
    for index in indices:
        key, views = read_scene(dataset, index, reference)
        if key in results or key in previous:
            raise ValueError(f"Duplicate scene: {key}")
        batch = compose(views)
        del views
        scene, cfg = _extract_sb_scene_from_batched_inputs(batch)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        predictions = pipeline(
            batch["img"][0],
            mode=mode,
            diagnostics=args.output
            / "loop"
            / scene["source_dataset"]
            / scene["scene_id"],
        )
        torch.cuda.synchronize()
        performance = {
            "inference_seconds": perf_counter() - start,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
        metrics, _ = evaluate_spatialbench_scene(
            scene, extract_predictions(predictions), **cfg
        )
        metrics["performance"] = performance
        metrics["motion_direction"] = direction_metrics_numpy(
            predictions["camera_poses"][0].numpy(), batch["sb_gt_c2w"][0].numpy()
        )
        results[key] = json_safe(metrics)
        save_json(partial, results)
        check_metric_coverage(key, reference[key], results[key])
        print(f"Rank {rank} completed {len(results)}/{len(indices)}: {key}", flush=True)
        del batch, scene, predictions
        gc.collect()
        torch.cuda.empty_cache()
    if world > 1:
        merged = [None] * world
        torch.distributed.all_gather_object(merged, results)
        results = {}
        for part in merged:
            if set(results) & set(part):
                raise ValueError("Duplicate scenes across ranks")
            results.update(part)
        torch.distributed.destroy_process_group()
    if rank != 0:
        return
    results.update(previous)
    if results.keys() != reference.keys():
        raise ValueError(f"Incomplete evaluation: {len(results)} scenes")
    save_json(args.output / "scenes.json", results)
    write_aggregate_outputs(results, args.output, stem="spatialbench_summary")
    (args.output / "metadata.json").write_text(
        json.dumps(
            {
                **pipeline.metadata,
                "protocol": "shared-dense-v1",
                "recipe": args.recipe,
                "scenes": len(results),
                "full_suite": len(reference) == 119,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
