"""Low-resolution patch-level depth probe."""
from typing import List, Optional, Tuple
import torch
import torch.nn as nn
from wm_common.utils.grid import create_uv_grid, position_grid_to_embed


class LowResDepthProbe(nn.Module):
    """Per-token MLP that decodes patch-resolution depth and confidence."""

    _FRAME_CHUNK: int = 8

    def __init__(self, dim_in: int, patch_size: int, layer_idx: int, hidden: int = 256, add_pos_embed: bool = True, pos_embed_ratio: float = 0.1) -> None:
        super().__init__()
        self.patch_size = int(patch_size)
        self.layer_idx = int(layer_idx)
        self.add_pos_embed = add_pos_embed
        self.pos_embed_ratio = pos_embed_ratio
        self.norm = nn.LayerNorm(dim_in, eps=1e-05)
        self.proj_in = nn.Linear(dim_in, hidden)
        self.act = nn.GELU()
        self.proj_out = nn.Linear(hidden, 2)

    def forward(self, token_list: List[Optional[torch.Tensor]], images: torch.Tensor, patch_start_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        tokens = token_list[self.layer_idx]
        if tokens is None:
            raise ValueError(
                f'Aggregator did not cache layer {self.layer_idx}, which LowResDepthProbe needs.')
        B, S, _, _ = tokens.shape
        if images.shape[0] != B or images.shape[1] != S:
            raise ValueError(
                f'LowResDepthProbe images shape {tuple(images.shape)} does not match tokens [B, S]=[{B}, {S}].')
        chunk = self._FRAME_CHUNK
        if not self.training and not torch.is_grad_enabled() and S >= chunk * 2:
            depths, confs = ([], [])
            for s in range(0, S, chunk):
                e = min(s + chunk, S)
                d, c = self._forward_frames(tokens[:, s:e], images[:, s:e], patch_start_idx)
                depths.append(d)
                confs.append(c)
            return (torch.cat(depths, dim=1), torch.cat(confs, dim=1))
        return self._forward_frames(tokens, images, patch_start_idx)

    def _forward_frames(self, tokens: torch.Tensor, images: torch.Tensor, patch_start_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        B, S, _, _ = tokens.shape
        _, _, _, height, width = images.shape
        if height % self.patch_size != 0 or width % self.patch_size != 0:
            raise ValueError(
                f'Input H and W must be divisible by patch_size, got H={height}, W={width}, patch_size={self.patch_size}.')
        ph = height // self.patch_size
        pw = width // self.patch_size
        n_patch = ph * pw
        x = tokens[:, :, patch_start_idx:]
        if x.shape[2] != n_patch:
            raise ValueError(
                f'LowResDepthProbe expected {n_patch} patch tokens (ph={ph}, pw={pw}) but token_list[{self.layer_idx}] has {x.shape[2]} after skipping {patch_start_idx} prefix tokens.')
        if x.dtype != torch.float32:
            x = x.float()
        x = x.reshape(B * S, n_patch, x.shape[-1])
        x = self.norm(x)
        x = self.act(self.proj_in(x))
        if self.add_pos_embed:
            pos = create_uv_grid(pw, ph, aspect_ratio=width / height,
                                 dtype=x.dtype, device=x.device)
            pos = position_grid_to_embed(pos, x.shape[-1])
            pos = pos.reshape(ph * pw, x.shape[-1]) * self.pos_embed_ratio
            x = x + pos[None]
        out = self.proj_out(x)
        out = out.reshape(B, S, ph, pw, 2)
        depth = torch.exp(out[..., 0:1])
        depth_conf = 1.0 + torch.exp(out[..., 1])
        return (depth, depth_conf)


__all__ = ['LowResDepthProbe']
