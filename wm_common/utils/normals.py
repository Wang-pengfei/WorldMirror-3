"""Camera-space surface normals for native H5 preparation and supervised training."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _surface_normal_from_xyz(
    xyz: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Average the valid, unit-length triangle normals around each pixel."""
    points = F.pad(xyz.permute(0, 3, 1, 2), (1, 1, 1, 1)).permute(0, 2, 3, 1)
    valid = F.pad(mask, (1, 1, 1, 1))
    # Consecutive neighbors form the up-left, left-down, down-right and right-up triangles.
    up = points[:, :-2, 1:-1] - xyz
    left = points[:, 1:-1, :-2] - xyz
    down = points[:, 2:, 1:-1] - xyz
    right = points[:, 1:-1, 2:] - xyz
    normals = torch.stack([
        torch.cross(up, left, dim=-1), torch.cross(left, down, dim=-1),
        torch.cross(down, right, dim=-1), torch.cross(right, up, dim=-1),
    ])
    normals = F.normalize(normals, dim=-1, eps=1e-6)
    up_ok, left_ok = valid[:, :-2, 1:-1], valid[:, 1:-1, :-2]
    down_ok, right_ok = valid[:, 2:, 1:-1], valid[:, 1:-1, 2:]
    triangles = torch.stack([up_ok & left_ok, left_ok & down_ok, down_ok & right_ok, right_ok & up_ok]) & mask
    count = triangles.sum(dim=0).unsqueeze(-1)
    mean = (normals * triangles.unsqueeze(-1)).sum(dim=0) / (count + 1e-8)
    normal = F.normalize(mean, dim=-1)
    facing_away = (normal * -xyz).sum(dim=-1, keepdim=True) < 0
    normal = torch.where(facing_away, -normal, normal) * (count > 0)
    return normal.permute(0, 3, 1, 2).contiguous(), (count > 0).permute(0, 3, 1, 2)


class Depth2Normal(nn.Module):
    """Differentiable depth-to-surface-normal conversion in camera coordinates."""

    def __init__(self) -> None:
        super().__init__()
        self._xy_cache: dict[tuple[int, int, torch.device], torch.Tensor] = {}

    def _pixel_grid(self, height: int, width: int, device: torch.device) -> torch.Tensor:
        key = (height, width, device)
        if key not in self._xy_cache:
            # Reuse the grid across views, but never retain every resolution
            # encountered by the dynamic sampler for the entire training run.
            self._xy_cache.clear()
            y, x = torch.meshgrid(
                torch.arange(height, dtype=torch.float32, device=device),
                torch.arange(width, dtype=torch.float32, device=device),
                indexing="ij",
            )
            ones = torch.ones((1, 1, height * width), dtype=torch.float32, device=device)
            xy = torch.stack((x, y)).reshape(1, 2, -1)
            self._xy_cache[key] = torch.cat([xy, ones], dim=1)
        return self._xy_cache[key]

    def forward(
        self,
        depth: torch.Tensor,
        intrinsics: torch.Tensor,
        masks: torch.Tensor | None = None,
        scale: float = 1.0,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Depth and masks may be ``[N,1,H,W]`` or ``[N,H,W]``. Return NCHW normals and mask."""
        if masks is None:
            masks = valid_mask
        if depth.ndim == 4:
            depth = depth.squeeze(1)
        if masks is None:
            masks = depth > 0
        elif masks.ndim == 4:
            masks = masks.squeeze(1)
        n, h, w = depth.shape
        with torch.autocast(device_type=depth.device.type, enabled=False):
            inv_k = torch.linalg.inv(intrinsics.float())[:, :3, :3]
            rays = torch.matmul(inv_k, self._pixel_grid(h, w, depth.device))
            points = depth.float().reshape(n, 1, -1) * rays
            # Scale corrects the z coordinate only, not the lateral coordinates.
            points = torch.cat((points[:, :2], points[:, 2:] / scale), dim=1)
            xyz = points.reshape(n, 3, h, w).permute(0, 2, 3, 1).contiguous()
            return _surface_normal_from_xyz(xyz, masks.bool())
