"""Per-frame view of a chunked reconstruction."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence
import torch
from .chunk_infer import ChunkResult, unproject_depth
from .sim3 import Sim3
__all__ = ['FrameGeometry']


@dataclass
class FrameGeometry:
    """Global, per-frame geometry."""
    depth: torch.Tensor
    conf: torch.Tensor
    valid: torch.Tensor
    c2w: torch.Tensor
    K: torch.Tensor
    chunk_id: torch.Tensor

    @property
    def num_frames(self) -> int:
        return int(self.depth.shape[0])

    @property
    def hw(self) -> tuple:
        return (int(self.depth.shape[1]), int(self.depth.shape[2]))

    @property
    def num_chunks(self) -> int:
        return int(self.chunk_id.max()) + 1 if self.num_frames else 0

    def to(self, device) -> 'FrameGeometry':
        return FrameGeometry(depth=self.depth.to(device), conf=self.conf.to(device), valid=self.valid.to(device), c2w=self.c2w.to(device), K=self.K.to(device), chunk_id=self.chunk_id.to(device))

    @staticmethod
    def from_chunks(chunks: Sequence[ChunkResult], transforms: Optional[Sequence[Sim3]] = None, *, num_frames: Optional[int] = None, device: Optional[torch.device] = None) -> 'FrameGeometry':
        """Assemble chunk predictions into a single frame-indexed structure."""
        if not chunks:
            raise ValueError('no chunk results given')
        if transforms is not None and len(transforms) != len(chunks):
            raise ValueError(f'transforms has {len(transforms)} entries for {len(chunks)} chunks')
        H, W = chunks[0].hw
        for c in chunks[1:]:
            if c.hw != (H, W):
                raise ValueError(f'chunk {c.spec.index} is {c.hw}, expected {(H, W)}')
        n = num_frames if num_frames is not None else max((c.spec.end for c in chunks))
        dev = device or chunks[0].depth.device
        depth = torch.zeros(n, H, W, dtype=torch.float32, device=dev)
        conf = torch.zeros(n, H, W, dtype=torch.float32, device=dev)
        valid = torch.zeros(n, H, W, dtype=torch.bool, device=dev)
        c2w = torch.eye(4, dtype=torch.float32, device=dev).repeat(n, 1, 1)
        K = torch.zeros(n, 3, 3, dtype=torch.float32, device=dev)
        chunk_id = torch.full((n,), -1, dtype=torch.long, device=dev)
        for ci, chunk in enumerate(chunks):
            T = None if transforms is None else transforms[ci]
            local_c2w = chunk.c2w.to(dev).float()
            local_depth = chunk.depth.to(dev).float()
            if T is not None:
                T32 = T.to(dtype=torch.float32, device=dev)
                local_c2w = T32.apply_c2w(local_c2w)
                local_depth = T32.apply_depth(local_depth)
            for li, g in enumerate(chunk.spec.indices):
                if chunk_id[g] >= 0:
                    continue
                depth[g] = local_depth[li]
                conf[g] = chunk.conf[li].to(dev).float()
                valid[g] = chunk.valid[li].to(dev)
                c2w[g] = local_c2w[li]
                K[g] = chunk.K[li].to(dev).float()
                chunk_id[g] = ci
        missing = torch.nonzero(chunk_id < 0, as_tuple=False).reshape(-1)
        if missing.numel():
            raise ValueError(
                f'{int(missing.numel())} frame(s) not covered by any chunk, first few: {missing[:8].tolist()}')
        return FrameGeometry(depth=depth, conf=conf, valid=valid, c2w=c2w, K=K, chunk_id=chunk_id)

    def camera_centers(self) -> torch.Tensor:
        """``(N, 3)`` camera centres in world space."""
        return self.c2w[:, :3, 3]

    def forward_axes(self) -> torch.Tensor:
        """``(N, 3)`` unit viewing directions (OpenCV: camera +z)."""
        f = self.c2w[:, :3, 2]
        return f / f.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    def median_depths(self, stride: int = 8) -> torch.Tensor:
        """``(N,)`` median valid depth per frame (0 where nothing is valid)."""
        s = max(1, int(stride))
        d = self.depth[:, ::s, ::s]
        v = self.valid[:, ::s, ::s]
        out = torch.zeros(self.num_frames, dtype=self.depth.dtype, device=self.depth.device)
        for i in range(self.num_frames):
            di = d[i][v[i]]
            if di.numel():
                out[i] = di.median()
        return out

    def scene_scale(self) -> torch.Tensor:
        """Scale-free reference length.

        Median distance of the camera centers to their mean, or the median scene
        depth when the cameras barely move.
        """
        c = self.camera_centers()
        spread = (c - c.mean(0)).norm(dim=-1).median()
        if spread > 1e-06:
            return spread
        med = self.median_depths()
        med = med[med > 0]
        return med.median() if med.numel() else torch.ones_like(spread)

    def world_points(self, frames: Optional[Sequence[int]] = None) -> torch.Tensor:
        """``(len(frames), H, W, 3)`` world points for the requested frames."""
        idx = torch.arange(self.num_frames, device=self.depth.device) if frames is None else torch.as_tensor(
            list(frames), dtype=torch.long, device=self.depth.device)
        return unproject_depth(self.depth[idx], self.c2w[idx], self.K[idx])

    def chunk_frames(self) -> Dict[int, List[int]]:
        """Map owning chunk index -> list of global frame indices."""
        out: Dict[int, List[int]] = {}
        for g, ci in enumerate(self.chunk_id.tolist()):
            out.setdefault(int(ci), []).append(g)
        return out
