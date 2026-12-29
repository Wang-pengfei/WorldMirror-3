"""Evaluate WorldMirror 3 or Delta3R with the SpatialBench paper protocol."""
from __future__ import annotations

import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from wm_common.evaluation import canonical_mode

from .data import FAR, SPLITS, discover, index_digest, inventory, load_scene
from .metrics import aggregate, evaluate, inverse


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("worldmirror3", "delta3r"))
    parser.add_argument("--recipe", choices=("direct", "kv", "vo"),
                        help="WorldMirror 3 uses direct. Delta3R uses kv (default) or vo.")
    parser.add_argument("--root", type=Path, required=True, help="Packed root containing sparse/, medium/, dense/ and pointcloud/")
    parser.add_argument("--density", choices=["all", *SPLITS], default="all")
    parser.add_argument("--dataset", choices=sorted(FAR), help="Evaluate a dataset subset")
    parser.add_argument("--scene", help="One scene_id from meta.json, e.g. dtu_rgbd_dtu_scan1_0_medium")
    parser.add_argument("--max-scenes", type=int, help="Limit scenes per density, never frames per scene")
    parser.add_argument("--skip-pointcloud", action="store_true", help="Skip TSDF/mesh metrics (partial run)")
    parser.add_argument("--check-data", action="store_true", help="Check scene indices, file counts and mesh paths only")
    parser.add_argument("--checkpoint", type=Path, help="Local model weights; otherwise use the inference resolver")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="CPU is for diagnostics only")
    parser.add_argument("--output", type=Path, default=Path("outputs/spatialbench"))
    parser.add_argument("--resume", action="store_true", help="Reuse completed scenes from an identical run")
    args = parser.parse_args(argv)
    if args.model == "worldmirror3":
        if args.recipe not in (None, "direct"):
            parser.error("WorldMirror 3 requires --recipe direct for the paper protocol")
        args.recipe = "direct"
    else:
        if args.recipe == "direct":
            parser.error("Delta3R requires --recipe kv or vo")
        args.recipe = args.recipe or "kv"
    if args.model == "delta3r" and args.device == "cpu" and not args.check_data:
        parser.error("Delta3R inference requires CUDA")
    if args.max_scenes is not None and args.max_scenes < 1:
        parser.error("--max-scenes must be positive")
    if args.density == "all" and (args.scene or args.dataset):
        parser.error("Choose a specific --density with --scene or --dataset")
    return args


def prepare(args):
    selected = {}
    for density in (SPLITS if args.density == "all" else [args.density]):
        scenes = discover(args.root, density, args.dataset, args.scene, args.max_scenes)
        for scene in scenes:
            inventory(scene)
            if scene.has_mesh and not args.skip_pointcloud:
                scene.mesh(args.root)
        print(f"{density}: {len(scenes)} scenes, {sum(len(s.indices) for s in scenes)} frames, "
              f"{sum(s.has_mesh for s in scenes) if not args.skip_pointcloud else 0} mesh evaluations")
        selected[density] = scenes
    return selected


@torch.inference_mode()
def predict(model, images, device):
    """Full RGB sequence, with predictions expressed in the first camera's frame."""
    rgb = torch.from_numpy(images).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
    rgb = rgb.contiguous().div_(255).unsqueeze(0)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        outputs = model(views={"img": rgb}, cond_flags=[0, 0, 0], is_inference=True)
    return adapt_predictions(outputs)


def adapt_predictions(outputs):
    depth = outputs["depth"][0]
    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    # Match the WorldMirror evaluation adapter before computing relative poses.
    # This changes only the coordinate frame, without using ground truth.
    c2w = outputs["camera_poses"][0].float().cpu().numpy()
    c2w = inverse(c2w[:1]) @ c2w
    return {
        "depth": depth.float().cpu().numpy(),
        "extrinsic": c2w[:, :3, :4],
        "intrinsic": outputs["camera_intrs"][0].float().cpu().numpy(),
    }


def _save(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def _run_info(args, selected, checkpoint):
    digest = hashlib.sha256()
    with checkpoint.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return {
        "protocol": "wm3-spatialbench-v2",
        "checkpoint_sha256": digest.hexdigest(),
        "torch": str(torch.__version__),
        "device": args.device,
        "width": 512,
        "align": 16,
        "cond_flags": [0, 0, 0],
        "depth_alignment": "scene_median",
        "pose_alignment": "first_camera",
        "pointcloud": not args.skip_pointcloud,
        "index_sha256": {name: index_digest(scenes) for name, scenes in selected.items()},
    }


def _prepare_output(args, info):
    manifest = args.output / "run.json"
    if args.resume:
        saved = json.loads(manifest.read_text()) if manifest.exists() else {}
        if "recipe" in saved:
            saved["recipe"] = canonical_mode(saved["recipe"])
        if saved != info:
            raise ValueError("Cannot resume: weights, selection, environment or protocol differ from run.json")
    else:
        if args.output.exists() and any(args.output.iterdir()):
            raise FileExistsError("Use a new --output directory or pass --resume for an identical run")
        args.output.mkdir(parents=True, exist_ok=True)
        _save(manifest, info)
    (args.output / "scenes").mkdir(exist_ok=True)


def _result_file(output, scene):
    # Scene IDs can contain path separators. Do not interpret them as output paths.
    return output / "scenes" / (hashlib.sha256(scene.key.encode()).hexdigest() + ".json")


def summarize(args, selected):
    results, summary = {}, {}
    for density, scenes in selected.items():
        rows = []
        for scene in scenes:
            record = json.loads(_result_file(args.output, scene).read_text())
            if (record["scene_id"], record["source_dataset"], record["tags"]["view_density"],
                    record["num_frames"]) != (scene.scene_id, scene.source, density, len(scene.indices)):
                raise ValueError(f"Inconsistent cached result for {scene.key}")
            results[scene.key] = record
            rows.append(record)
        metrics = aggregate(rows)
        expected = {"camera/auc_30": len(rows), "depth/abs_rel": sum(s.source != "kitti_odometry" for s in scenes)}
        if density != "sparse":
            expected["trajectory/ate"] = len(rows)
            if not args.skip_pointcloud:
                expected["pointcloud_pred_pose/f_score"] = sum(s.has_mesh for s in scenes)
        for key, n in expected.items():
            if metrics["metric_counts"].get(key, 0) != n:
                raise ValueError(f"{density}: expected {n} values of {key}; not reporting an incomplete mean")
        metrics["full_split"] = (index_digest(scenes) == SPLITS[density][2]
                                 and (density == "sparse" or not args.skip_pointcloud))
        summary[density] = metrics
        label = "full split" if metrics["full_split"] else "subset / partial"
        print(f"{density} ({label}):", {k: metrics["scene_weighted"][k] for k, n in expected.items() if n})
    # Keep the paper filenames for existing scripts and expose the common run layout.
    _save(args.output / "spatialbench_scenes.json", results)
    _save(args.output / "scenes.json", results)
    info = json.loads((args.output / "run.json").read_text())
    _save(args.output / "metadata.json", {
        "model": info.get("model", "worldmirror3"), "recipe": args.recipe, "protocol": info["protocol"],
        "checkpoint_sha256": info["checkpoint_sha256"], "scenes": len(results),
        "full_suite": set(summary) == set(SPLITS) and all(m["full_split"] for m in summary.values()),
    })
    _save(args.output / "spatialbench_summary.json", summary)
    return summary


def run(args, selected, rank, world):
    if args.device == "cuda":
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("Use a BF16-capable GPU for the paper protocol")
    device = torch.device(args.device)
    if not args.skip_pointcloud and any(s.has_mesh for scenes in selected.values() for s in scenes):
        from wm_common.evaluation import check_open3d

        try:
            check_open3d()
        except RuntimeError as exc:
            raise RuntimeError(f"{exc} Use --skip-pointcloud to omit TSDF.") from exc
    if args.model == "worldmirror3":
        from worldmirror3.runtime.model import load_model
        from worldmirror3.runtime.weights import resolve_checkpoint

        checkpoint = resolve_checkpoint(args.checkpoint)
        info = _run_info(args, selected, checkpoint)
    else:
        from wm_common.acceleration import current
        from delta3r.pipeline import Delta3RPipeline
        from delta3r.weights import resolve_checkpoint

        device = torch.device("cuda", torch.cuda.current_device())
        checkpoint = resolve_checkpoint(args.checkpoint)
        info = _run_info(args, selected, checkpoint)
        info.pop("cond_flags")
        info.update(model="delta3r", recipe=args.recipe, backend=current(device, "delta3r").backend)
    if rank == 0:
        _prepare_output(args, info)
    if world > 1:
        dist.barrier()
        if json.loads((args.output / "run.json").read_text()) != info:
            raise ValueError("All processes must share the same output directory, checkpoint and protocol")

    model = None
    for scenes in selected.values():
        # torchrun distributes *scenes*, never parts of a sequence. No padding or duplicated samples.
        for scene in scenes[rank::world]:
            path = _result_file(args.output, scene)
            if args.resume and path.is_file():
                continue
            if model is None:
                if args.model == "worldmirror3":
                    model = load_model(checkpoint, device)
                else:
                    model = Delta3RPipeline(checkpoint, "delta3r", device=device)
            print(f"[rank {rank}] {scene.key} ({len(scene.indices)} views)", flush=True)
            data = load_scene(scene, width=info["width"])
            if args.model == "worldmirror3":
                predictions = predict(model, data["images"], device)
            else:
                rgb = torch.from_numpy(data["images"]).permute(0, 3, 1, 2).contiguous().float().div_(255)
                predictions = adapt_predictions(model(rgb, mode=args.recipe))
                del rgb
            mesh = scene.mesh(args.root) if scene.has_mesh and not args.skip_pointcloud else None
            _save(path, evaluate(scene, data, predictions, mesh))
            del data, predictions
    del model
    if world > 1:
        dist.barrier()
    if rank == 0:
        return summarize(args, selected)


def main(argv=None):
    args = parse_args(argv)
    selected = prepare(args)
    if args.check_data:
        return
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world == 1:
        return run(args, selected, 0, 1)
    # Only two synchronization points. Each GPU runs independent full-scene inference.
    dist.init_process_group(backend="gloo", timeout=timedelta(hours=24))
    try:
        return run(args, selected, dist.get_rank(), world)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
