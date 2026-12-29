from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import torch
from .chunk_infer import ChunkResult
from .frames import FrameGeometry
from .sim3 import Sim3, so3_exp, so3_log


@dataclass
class WindowAlignConfig:
    min_depth_pairs: int = 16
    scale_min: float = 0.001
    scale_max: float = 1000.0
    device: str = "cpu"
    verbose: bool = True


def _shared_indices(prev: ChunkResult, cur: ChunkResult) -> List[int]:
    prev_indices = set(prev.spec.indices)
    return [index for index in cur.spec.indices if index in prev_indices]


def _apply_sim3_to_chunk(chunk: ChunkResult, transform: Sim3) -> ChunkResult:
    device = transform.rot.device
    dtype = torch.float32
    return ChunkResult(
        spec=chunk.spec,
        depth=transform.apply_depth(chunk.depth.to(device=device, dtype=dtype)),
        conf=chunk.conf.to(device=device, dtype=dtype),
        c2w=transform.apply_c2w(chunk.c2w.to(device=device, dtype=dtype)),
        K=chunk.K.to(device=device, dtype=dtype),
        valid=chunk.valid.to(device=device),
        forward_seconds=chunk.forward_seconds,
    )


def _geometric_median(
    values: torch.Tensor, *, max_iters: int = 50, eps: float = 1e-06
) -> torch.Tensor:
    if values.ndim != 2 or values.shape[0] < 1:
        raise ValueError(f"values must be (N,D), got {tuple(values.shape)}")
    estimate = values.mean(dim=0)
    for _ in range(max_iters):
        distances = torch.linalg.norm(values - estimate, dim=-1).clamp_min(1e-08)
        weights = distances.reciprocal()
        updated = (values * weights[:, None]).sum(dim=0) / weights.sum()
        if torch.linalg.norm(updated - estimate) < eps:
            estimate = updated
            break
        estimate = updated
    return estimate


def _rotation_geodesic_median(
    rotations: torch.Tensor, *, max_iters: int = 50, eps: float = 1e-06
) -> torch.Tensor:
    if rotations.ndim != 3 or rotations.shape[-2:] != (3, 3):
        raise ValueError(f"rotations must be (N,3,3), got {tuple(rotations.shape)}")
    estimate = rotations[0]
    for _ in range(max_iters):
        residual = so3_log(rotations @ estimate.transpose(-1, -2))
        delta = _geometric_median(residual, max_iters=30, eps=eps)
        if torch.linalg.norm(delta) < eps:
            break
        estimate = so3_exp(delta) @ estimate
    return estimate


def _shared_window_tensors(
    prev_aligned: ChunkResult,
    cur_raw: ChunkResult,
    shared: Sequence[int],
    device: torch.device,
):
    prev_local = torch.tensor(
        [prev_aligned.spec.local_index(index) for index in shared],
        dtype=torch.long,
        device=device,
    )
    cur_local = torch.tensor(
        [cur_raw.spec.local_index(index) for index in shared],
        dtype=torch.long,
        device=device,
    )
    return {
        "prev_depth": prev_aligned.depth.to(device=device, dtype=torch.float32)[
            prev_local
        ],
        "cur_depth": cur_raw.depth.to(device=device, dtype=torch.float32)[cur_local],
        "prev_valid": prev_aligned.valid.to(device=device)[prev_local],
        "cur_valid": cur_raw.valid.to(device=device)[cur_local],
        "prev_c2w": prev_aligned.c2w.to(device=device, dtype=torch.float32)[prev_local],
        "cur_c2w": cur_raw.c2w.to(device=device, dtype=torch.float32)[cur_local],
    }


def _valid_depth_ratio_mask(tensors) -> torch.Tensor:
    return (
        tensors["prev_valid"]
        & tensors["cur_valid"]
        & torch.isfinite(tensors["prev_depth"])
        & torch.isfinite(tensors["cur_depth"])
        & (tensors["prev_depth"] > 0)
        & (tensors["cur_depth"] > 0)
    )


@torch.no_grad()
def estimate_pairwise_window_sim3(
    prev_aligned: ChunkResult,
    cur_raw: ChunkResult,
    cfg: Optional[WindowAlignConfig] = None,
) -> Tuple[Sim3, Dict[str, object]]:
    cfg = cfg or WindowAlignConfig()
    device = torch.device(cfg.device)
    shared = _shared_indices(prev_aligned, cur_raw)
    if not shared:
        raise ValueError(
            f"window {cur_raw.spec.index} shares no frame with window {prev_aligned.spec.index}"
        )
    tensors = _shared_window_tensors(prev_aligned, cur_raw, shared, device)
    valid = _valid_depth_ratio_mask(tensors)
    frame_log_scales = []
    valid_depth_pairs = 0
    for frame_offset in range(len(shared)):
        ratios = (
            tensors["prev_depth"][frame_offset][valid[frame_offset]]
            / tensors["cur_depth"][frame_offset][valid[frame_offset]]
        )
        ratios = ratios[torch.isfinite(ratios) & (ratios > 0)]
        valid_depth_pairs += int(ratios.numel())
        if ratios.numel() >= int(cfg.min_depth_pairs):
            frame_log_scales.append(ratios.log().median())
    if frame_log_scales:
        scale = (
            torch.stack(frame_log_scales)
            .median()
            .exp()
            .clamp(min=float(cfg.scale_min), max=float(cfg.scale_max))
        )
        scale_fallback = None
    else:
        scale = torch.ones((), dtype=torch.float32, device=device)
        scale_fallback = "insufficient_valid_depth_pairs"
    rotations = tensors["prev_c2w"][:, :3, :3] @ tensors["cur_c2w"][
        :, :3, :3
    ].transpose(-1, -2)
    rot = _rotation_geodesic_median(rotations)
    translations = tensors["prev_c2w"][:, :3, 3] - scale * torch.einsum(
        "ij,fj->fi", rot, tensors["cur_c2w"][:, :3, 3]
    )
    trans = _geometric_median(translations)
    transform = Sim3(scale=scale, rot=rot, trans=trans)
    rotation_residual_deg = torch.rad2deg(
        torch.linalg.norm(so3_log(rotations @ rot.transpose(-1, -2)), dim=-1)
    )
    translation_residual = torch.linalg.norm(translations - trans[None], dim=-1)
    rotation_deg = torch.rad2deg(
        torch.acos(((torch.trace(rot) - 1.0) * 0.5).clamp(-1.0, 1.0))
    )
    return (
        transform,
        {
            "boundary": f"{prev_aligned.spec.index}->{cur_raw.spec.index}",
            "shared_frames": len(shared),
            "shared_start": int(shared[0]),
            "shared_end": int(shared[-1]),
            "anchor_frame": None,
            "method": "overlap_robust_pose_depth",
            "scale": float(scale),
            "rotation_deg": float(rotation_deg),
            "translation_norm": float(trans.norm()),
            "valid_depth_pairs": valid_depth_pairs,
            "valid_scale_frames": len(frame_log_scales),
            "scale_fallback": scale_fallback,
            "rotation_residual_median_deg": float(rotation_residual_deg.median()),
            "rotation_residual_max_deg": float(rotation_residual_deg.max()),
            "translation_residual_median": float(translation_residual.median()),
            "translation_residual_max": float(translation_residual.max()),
        },
    )


def _stitch_later_window_owned(
    chunks: Sequence[ChunkResult],
    transforms: Sequence[Sim3],
    *,
    num_frames: int,
    device: torch.device,
) -> FrameGeometry:
    if not chunks:
        raise ValueError("no window results given")
    if len(chunks) != len(transforms):
        raise ValueError("windows/transforms length mismatch")
    height, width = chunks[0].hw
    depth = torch.zeros(num_frames, height, width, dtype=torch.float32, device=device)
    conf = torch.zeros_like(depth)
    valid = torch.zeros(num_frames, height, width, dtype=torch.bool, device=device)
    c2w = torch.eye(4, dtype=torch.float32, device=device).repeat(num_frames, 1, 1)
    intrinsics = torch.zeros(num_frames, 3, 3, dtype=torch.float32, device=device)
    window_id = torch.full((num_frames,), -1, dtype=torch.long, device=device)
    for window_index, (chunk, transform) in enumerate(zip(chunks, transforms)):
        if chunk.hw != (height, width):
            raise ValueError(
                f"window {window_index} has resolution {chunk.hw}, expected {(height, width)}"
            )
        aligned = _apply_sim3_to_chunk(chunk, transform)
        for local_index, global_index in enumerate(chunk.spec.indices):
            depth[global_index] = aligned.depth[local_index]
            conf[global_index] = aligned.conf[local_index]
            valid[global_index] = aligned.valid[local_index]
            c2w[global_index] = aligned.c2w[local_index]
            intrinsics[global_index] = aligned.K[local_index]
            window_id[global_index] = window_index
    missing = torch.nonzero(window_id < 0, as_tuple=False).flatten()
    if missing.numel():
        raise ValueError(
            f"{int(missing.numel())} frame(s) missing after window stitching: {missing[:8].tolist()}"
        )
    return FrameGeometry(
        depth=depth, conf=conf, valid=valid, c2w=c2w, K=intrinsics, chunk_id=window_id
    )


@torch.no_grad()
def align_windows_pairwise(
    chunks: Sequence[ChunkResult],
    cfg: Optional[WindowAlignConfig] = None,
    *,
    num_frames: Optional[int] = None,
) -> Tuple[FrameGeometry, List[Sim3], torch.Tensor, torch.Tensor, Dict[str, object]]:
    if not chunks:
        raise ValueError("no window results given")
    cfg = cfg or WindowAlignConfig()
    device = torch.device(cfg.device)
    if num_frames is None:
        num_frames = max((chunk.spec.end for chunk in chunks))
    transforms: List[Sim3] = [Sim3.identity(dtype=torch.float32, device=device)]
    aligned_prev = _apply_sim3_to_chunk(chunks[0], transforms[0])
    boundary_stats: List[Dict[str, object]] = []
    for current in chunks[1:]:
        transform, stats = estimate_pairwise_window_sim3(aligned_prev, current, cfg)
        transforms.append(transform)
        aligned_prev = _apply_sim3_to_chunk(current, transform)
        boundary_stats.append(stats)
        if cfg.verbose:
            print(
                f"[window-align] {stats['boundary']} shared={stats['shared_frames']} depth_pairs={stats['valid_depth_pairs']} scale={stats['scale']:.6f} rot={stats['rotation_deg']:.3f}deg trans={stats['translation_norm']:.4f}"
            )
    geometry = _stitch_later_window_owned(
        chunks, transforms, num_frames=int(num_frames), device=device
    )
    window_scales = torch.tensor(
        [float(transform.scale) for transform in transforms],
        dtype=geometry.depth.dtype,
        device=geometry.depth.device,
    )
    depth_scale = window_scales[geometry.chunk_id]
    depth_shift = torch.zeros_like(depth_scale)
    stats = {
        "assembled": True,
        "assembly_mode": "window_pairwise",
        "alignment_method": "overlap_robust_pose_depth",
        "num_frames": geometry.num_frames,
        "num_windows": len(chunks),
        "window_forward_seconds": [chunk.forward_seconds for chunk in chunks],
        "boundary_alignment": boundary_stats,
        "gradient_refinement": False,
        "global_sim3_optimization": False,
        "overlap_ownership": "later_window",
    }
    return (geometry, transforms, depth_scale, depth_shift, stats)
