from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence
import time
import torch
from .chunker import ChunkSpec


def unproject_depth(
    depth: torch.Tensor, c2w: torch.Tensor, K: torch.Tensor
) -> torch.Tensor:
    if depth.ndim != 3:
        raise ValueError(f"depth must be (S, H, W), got {tuple(depth.shape)}")
    S, H, W = depth.shape
    dtype, device = (depth.dtype, depth.device)
    v, u = torch.meshgrid(
        torch.arange(H, dtype=dtype, device=device),
        torch.arange(W, dtype=dtype, device=device),
        indexing="ij",
    )
    fx = K[:, 0, 0].view(S, 1, 1)
    fy = K[:, 1, 1].view(S, 1, 1)
    cx = K[:, 0, 2].view(S, 1, 1)
    cy = K[:, 1, 2].view(S, 1, 1)
    x = (u.unsqueeze(0) - cx) * depth / fx
    y = (v.unsqueeze(0) - cy) * depth / fy
    cam = torch.stack([x, y, depth], dim=-1)
    R = c2w[:, :3, :3]
    t = c2w[:, :3, 3]
    return torch.einsum("shwi,sji->shwj", cam, R) + t[:, None, None, :]


@dataclass
class ChunkResult:
    spec: ChunkSpec
    depth: torch.Tensor
    conf: torch.Tensor
    c2w: torch.Tensor
    K: torch.Tensor
    valid: torch.Tensor
    forward_seconds: float = 0.0

    @property
    def size(self) -> int:
        return self.depth.shape[0]

    @property
    def hw(self) -> tuple:
        return (int(self.depth.shape[1]), int(self.depth.shape[2]))

    def frame_slice(self, global_index: int) -> Dict[str, torch.Tensor]:
        i = self.spec.local_index(global_index)
        return {
            "depth": self.depth[i],
            "conf": self.conf[i],
            "c2w": self.c2w[i],
            "K": self.K[i],
            "valid": self.valid[i],
        }

    def world_points(
        self,
        global_indices: Optional[Sequence[int]] = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        if global_indices is None:
            sel = list(range(self.size))
        else:
            sel = [self.spec.local_index(g) for g in global_indices]
        idx = torch.as_tensor(sel, dtype=torch.long)
        return unproject_depth(
            self.depth[idx].to(dtype), self.c2w[idx].to(dtype), self.K[idx].to(dtype)
        )


def extract_chunk_fields(preds: Dict[str, torch.Tensor], hw: tuple) -> Dict[str, torch.Tensor]:
    if "depth" not in preds:
        raise KeyError(
            f"model predictions have no 'depth'; chunked assembly needs a depth head. Available keys: {sorted(preds.keys())}"
        )
    depth = preds["depth"][0]
    if depth.ndim == 4:
        depth = depth[..., 0]
    depth = depth.detach().float()
    S, H, W = depth.shape
    if (H, W) != tuple(hw):
        raise ValueError(f"predicted depth {H}x{W} != image {hw[0]}x{hw[1]}")
    if "camera_poses" not in preds or "camera_intrs" not in preds:
        raise KeyError(
            f"model predictions must contain 'camera_poses' (c2w) and 'camera_intrs'. Available keys: {sorted(preds.keys())}"
        )
    c2w = preds["camera_poses"][0].detach().float()
    if c2w.shape[-2:] == (3, 4):
        eye = torch.zeros(S, 4, 4, dtype=c2w.dtype, device=c2w.device)
        eye[:, :3, :4] = c2w
        eye[:, 3, 3] = 1.0
        c2w = eye
    K = preds["camera_intrs"][0].detach().float()[..., :3, :3]
    conf_src = None
    for key in ("depth_conf", "pts3d_conf"):
        if key in preds and preds[key] is not None:
            conf_src = preds[key][0].detach().float()
            break
    conf = torch.ones_like(depth) if conf_src is None else conf_src
    if conf.ndim == 4:
        conf = conf[..., 0]
    conf = conf.clamp_min(0.0)
    valid = torch.isfinite(depth) & (depth > 0)
    for key in ("depth_mask", "sky_mask"):
        if key in preds and preds[key] is not None:
            m = preds[key][0].detach().float()
            if m.ndim == 4:
                m = m[..., 0]
            valid = valid & (m > 0.5)
            break
    return {"depth": depth, "conf": conf, "c2w": c2w, "K": K, "valid": valid}


def run_chunked_inference(
    model,
    images: torch.Tensor,
    specs: Sequence[ChunkSpec],
    *,
    device: Optional[torch.device] = None,
    amp: bool = True,
    store_device: str = "cpu",
    empty_cache: bool = True,
    progress: Optional[Callable[[str], None]] = print,
) -> List[ChunkResult]:
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"images must be (N, 3, H, W), got {tuple(images.shape)}")
    n_frames, _, H, W = images.shape
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(amp) and device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_amp else torch.float32
    results: List[ChunkResult] = []
    for spec in specs:
        idx = torch.as_tensor(spec.indices, dtype=torch.long)
        views = {"img": images[idx].unsqueeze(0).to(device, non_blocking=True)}
        if progress is not None:
            progress(
                f"[chunk {spec.index}] frames {spec.start}..{spec.end - 1} (n={spec.size}) {H}x{W}"
            )
        t0 = time.perf_counter()
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                preds = model(views=views)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        fields = extract_chunk_fields(preds, (H, W))
        results.append(
            ChunkResult(
                spec=spec,
                depth=fields["depth"].to(store_device),
                conf=fields["conf"].to(store_device),
                c2w=fields["c2w"].to(store_device),
                K=fields["K"].to(store_device),
                valid=fields["valid"].to(store_device),
                forward_seconds=dt,
            )
        )
        del preds, views, fields
        if empty_cache and device.type == "cuda":
            torch.cuda.empty_cache()
        if progress is not None:
            progress(f"[chunk {spec.index}] done in {dt:.2f}s")
    return results
