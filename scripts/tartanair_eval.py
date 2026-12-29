"""Compare TartanAir clips before and after training, without augmentation."""
import argparse
from contextlib import redirect_stdout
import json
import math
from pathlib import Path
from statistics import mean
import sys

import torch
from safetensors.torch import load_file

from wm_common.data.config import resolve_policy
from wm_common.data.plan import BatchPlan, Slot
from wm_common.data.reader import ClipDecoder
from wm_common.data.schema import Selection
from wm_common.evaluation.spatialbench_metrics.pose import (
    _c2w_to_w2c, compute_pose_metrics, compute_trajectory_metrics,
)


def clips(args):
    reader = ClipDecoder()
    policy = resolve_policy(args.model, selection="temporal", augment=False,
                            scale={"method": "none"}, supervision={"depth", "camera"})
    for source, paths, height in (("tartanair", args.v1, 144), ("tartanair_v2", args.v2, 192)):
        for path in paths:
            selection = Selection(source, path.name, tuple(range(64)), 42, 0)
            slot = Slot(0, selection)
            plan = BatchPlan(0, 0, 192, height, 64, 64, (slot,))
            batch = reader.read_slot(plan, slot, path.parent, policy)
            yield source, path, batch


def build(model):
    if model == "delta3r":
        from delta3r.training.model import Delta3RTraining
        return Delta3RTraining()
    from omegaconf import OmegaConf
    from worldmirror3.models.worldmirror import WorldMirror
    config = OmegaConf.load(Path(__file__).resolve().parents[1] / "worldmirror3/configs/model.yaml")
    return WorldMirror(**config.model)


def load(net, model, path):
    if path == "hf" and model == "delta3r":
        from delta3r.weights import download_training_checkpoint
        path = download_training_checkpoint()
    elif path == "hf" and model == "worldmirror3":
        from worldmirror3.runtime.weights import download_checkpoint
        path = download_checkpoint()
    path = Path(path)
    if path.suffix == ".safetensors":
        state = {k.removeprefix("model."): v for k, v in load_file(str(path)).items()}
    else:
        checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        state = {k.removeprefix("model."): v for k, v in checkpoint["state_dict"].items()
                 if k.startswith("model.")}
    # Delta3R inference weights omit the two auxiliary heads, unused by the metrics.
    if model == "delta3r" and not any(k.startswith("depth_head_aux.") for k in state):
        state.update(net.depth_head_aux.state_dict(prefix="depth_head_aux."))
    net.load_state_dict(state, strict=True)


def relative_rotations(poses):
    rotation = poses[0, :, :3, :3].double()
    return rotation[0].T @ rotation


@torch.no_grad()
def measure(net, model, batch):
    torch.manual_seed(42)
    images = batch["img"].cuda()
    if model == "worldmirror3":
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(views={"img": images}, cond_flags=[0, 0, 0], is_inference=True)
        poses = out["camera_poses"]
    else:
        out = net(images)
        poses, _ = net.transform_camera_vector(out["camera_params"].float(), *images.shape[-2:])
    depth = batch["depthmap"].cuda().float()
    mask = batch["valid_mask"].cuda().bool() & (depth > 0)
    if not mask.any():
        raise ValueError("No valid depth pixels")
    pred = out["depth"].float().reshape_as(depth)[mask]
    target = depth[mask]
    scale = target.median() / pred.median()
    absrel = (pred * scale / target - 1).abs().mean()
    diff = relative_rotations(poses).transpose(-1, -2) @ relative_rotations(batch["camera_poses"].cuda())
    cosine = (diff.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    degrees = torch.rad2deg(torch.acos(cosine.clamp(-1, 1)))[1:].mean()
    pred_c2w = poses[0, :, :3, :4].double().cpu().numpy()
    gt_c2w = batch["camera_poses"][0, :, :3, :4].double().cpu().numpy()
    metrics = dict(absrel=float(absrel), rotation_deg=float(degrees))
    # Keep SpatialBench diagnostics out of the JSON lines on stdout.
    with redirect_stdout(sys.stderr):
        metrics.update(compute_pose_metrics(_c2w_to_w2c(pred_c2w), _c2w_to_w2c(gt_c2w)))
        metrics.update(compute_trajectory_metrics(pred_c2w, gt_c2w))
    if not all(math.isfinite(v) for v in metrics.values()):
        raise ValueError("Nonfinite geometry metric")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["delta3r", "worldmirror3"])
    parser.add_argument("--weights", required=True, nargs="+", help="Release weights and trained checkpoints")
    parser.add_argument("--run-dir", type=Path, help="Prepared TartanAir run (default: runs/tartan)")
    for name in ("v1", "v2"):
        parser.add_argument("--" + name, nargs="+", type=Path, help="Override with explicit H5 trajectories")
    args = parser.parse_args()
    if bool(args.v1) != bool(args.v2) or (args.run_dir and args.v1):
        parser.error("Use --run-dir or provide both --v1 and --v2")
    if not args.v1:
        val = (args.run_dir or Path("runs/tartan")) / "val"
        args.v1, args.v2 = [val / "v1/P000.h5"], [val / "v2/P000.h5"]
    for path in args.v1 + args.v2:
        if not path.is_file():
            parser.error(f"Missing {path}. Prepare a run with --tartanair or specify --v1 and --v2.")
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("high")
    net = build(args.model).cuda().eval()
    data = list(clips(args))
    for path in args.weights:
        load(net, args.model, path)
        results = []
        for source, clip, batch in data:
            result = measure(net, args.model, batch)
            results.append(result)
            print(json.dumps(dict(model=args.model, weights=str(path), source=source,
                                  clip=str(clip), **result)), flush=True)
        averages = {key: mean(r[key] for r in results) for key in results[0]}
        print(json.dumps(dict(model=args.model, weights=str(path), clips=len(results),
                              mean=averages)), flush=True)


if __name__ == "__main__":
    main()
