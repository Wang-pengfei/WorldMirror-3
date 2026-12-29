"""Independent patch-resolution depth/confidence probe."""

import torch
from torch import nn

from wm_common.utils.grid import create_uv_grid, position_grid_to_embed


class LowResDepthProbe(nn.Module):
    def __init__(
        self, dim_in, patch_size, layer_idx, hidden=256,
        add_pos_embed=True, pos_embed_ratio=0.1,
    ):
        super().__init__()
        self.patch_size = int(patch_size)
        self.layer_idx = int(layer_idx)
        self.add_pos_embed = add_pos_embed
        self.pos_embed_ratio = pos_embed_ratio
        self.norm = nn.LayerNorm(dim_in, eps=1e-5)
        self.proj_in = nn.Linear(dim_in, hidden)
        self.act = nn.GELU()
        self.proj_out = nn.Linear(hidden, 2)

    def forward(self, token_list, images, patch_start_idx):
        tokens = token_list[self.layer_idx]
        if tokens is None:
            raise ValueError(f"LowResDepthProbe needs cached layer {self.layer_idx}")
        batch, frames, _, _ = tokens.shape
        height, width = images.shape[-2:]
        if images.shape[:2] != tokens.shape[:2]:
            raise ValueError("LowResDepthProbe image/token batch and frames differ")
        if height % self.patch_size or width % self.patch_size:
            raise ValueError("LowResDepthProbe image size must be divisible by patch size")
        ph, pw = height // self.patch_size, width // self.patch_size
        x = tokens[:, :, patch_start_idx:]
        if x.shape[2] != ph * pw:
            raise ValueError("LowResDepthProbe patch token count does not match image grid")
        x = x.float().reshape(batch * frames, ph * pw, x.shape[-1])
        x = self.act(self.proj_in(self.norm(x)))
        if self.add_pos_embed:
            pos = create_uv_grid(
                pw, ph, aspect_ratio=width / height, dtype=x.dtype, device=x.device,
            )
            pos = position_grid_to_embed(pos, x.shape[-1])
            x = x + pos.reshape(ph * pw, x.shape[-1])[None] * self.pos_embed_ratio
        out = self.proj_out(x).reshape(batch, frames, ph, pw, 2)
        return torch.exp(out[..., :1]), 1.0 + torch.exp(out[..., 1])
