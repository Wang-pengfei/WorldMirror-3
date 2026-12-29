"""Camera head with a self-attention trunk over camera and register tokens."""
from typing import List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from worldmirror3.models.layers.dinov3 import DinoV3LayerScale, DinoV3LinearKMaskedBias, DinoV3SelfAttentionBlock


class CameraHead(nn.Module):
    """Predict per-frame camera parameters from the special (non-patch) tokens.

    The output vector is ``[translation (3), quaternion xyzw (4), fov (2)]``.
    Intermediate-layer camera tokens can be decoded in the same pass.
    """

    def __init__(self, dim_in: int = 2048, patch_start_idx: int = 17, trunk_depth: int = 4, num_heads: int = 16, ffn_ratio: float = 4.0, init_values: Optional[float] = 1e-05, mlp_hidden_ratio: int = 2, out_dim: int = 9) -> None:
        super().__init__()
        if patch_start_idx <= 0:
            raise ValueError(f'patch_start_idx must be positive, got {patch_start_idx}')
        self.out_dim = out_dim
        self.depth = trunk_depth
        self.patch_start_idx = int(patch_start_idx)
        self.token_norm = nn.LayerNorm(dim_in, eps=1e-05)
        self.trunk = nn.ModuleList([DinoV3SelfAttentionBlock(dim=dim_in, num_heads=num_heads, ffn_ratio=ffn_ratio, qkv_bias=True,
                                   proj_bias=True, ffn_bias=True, init_values=init_values, use_qk_norm=False, mask_k_bias=True) for _ in range(trunk_depth)])
        self.trunk_norm = nn.LayerNorm(dim_in, eps=1e-05)
        if mlp_hidden_ratio < 1:
            raise ValueError(f'mlp_hidden_ratio must be >= 1, got {mlp_hidden_ratio}')
        hidden = dim_in // mlp_hidden_ratio
        self.camera_branch = nn.Sequential(
            nn.Linear(dim_in, hidden, bias=True), nn.GELU(), nn.Linear(hidden, out_dim, bias=True))
        self._init_weights()

    def _init_weights(self) -> None:
        """Apply the standard DINOv3 weight initialization to every submodule."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
                if isinstance(m, DinoV3LinearKMaskedBias) and getattr(m, 'bias_mask', None) is not None:
                    o = m.out_features
                    m.bias_mask.fill_(1)
                    m.bias_mask[o // 3:2 * o // 3].fill_(0)
            elif isinstance(m, nn.LayerNorm):
                m.reset_parameters()
            elif isinstance(m, DinoV3LayerScale):
                m.reset_parameters()

    def forward(self, feat_seq: List[Optional[torch.Tensor]], extra_cam_tokens: Optional[List[torch.Tensor]] = None) -> List[torch.Tensor]:
        """Predict per-frame camera parameters in one pass.

        Returns a one-element list. Without ``extra_cam_tokens`` it holds a
        ``[B, S, out_dim]`` tensor; otherwise a dict with ``primary`` and
        ``extra`` (``[num_extra, B, S, out_dim]``) predictions.
        """
        tokens = feat_seq[-1]
        if tokens is None:
            raise ValueError(
                'Aggregator did not cache the final layer, which CameraHead needs.')
        patch_start_idx = self.patch_start_idx
        batch_size, num_frames, num_tokens, channels = tokens.shape
        if patch_start_idx > num_tokens:
            raise ValueError(
                f'patch_start_idx ({patch_start_idx}) exceeds token length ({num_tokens})')
        primary_prefix = tokens[:, :, :patch_start_idx]
        # During FSDP recomputation the weights are tensor views, not registered
        # Parameters. The first operation's weight is still available.
        head_device = self.token_norm.weight.device
        if primary_prefix.device != head_device:
            primary_prefix = primary_prefix.to(head_device)
        if primary_prefix.dtype != torch.float32:
            primary_prefix = primary_prefix.float()
        num_extra = 0
        if extra_cam_tokens is not None and len(extra_cam_tokens) > 0:
            num_extra = len(extra_cam_tokens)
            for idx, extra in enumerate(extra_cam_tokens):
                if extra is None:
                    raise ValueError(
                        f'extra_cam_tokens[{idx}] is None; expected a tensor of shape [B, S, {patch_start_idx}, {channels}]')
                if extra.dim() != 4 or extra.shape[1:] != (num_frames, patch_start_idx, channels):
                    raise ValueError(
                        f'extra_cam_tokens[{idx}] has shape {tuple(extra.shape)}; expected [B, {num_frames}, {patch_start_idx}, {channels}]')
            extras_fp32 = []
            for extra in extra_cam_tokens:
                if extra.device != head_device:
                    extra = extra.to(head_device)
                extras_fp32.append(extra.float() if extra.dtype != torch.float32 else extra)
            stacked = torch.stack([primary_prefix] + extras_fp32, dim=0)
        else:
            stacked = primary_prefix.unsqueeze(0)
        total_b = stacked.shape[0] * batch_size
        flat = stacked.reshape(total_b, num_frames * patch_start_idx, channels)
        flat = self.token_norm(flat)
        for block in self.trunk:
            flat = block(flat, None)
        flat = flat.reshape(total_b, num_frames, patch_start_idx, channels)
        camera_tokens = self.trunk_norm(flat[:, :, 0])
        cam_params_flat = _apply_camera_activation(self.camera_branch(camera_tokens))
        if num_extra > 0:
            cam_params_view = cam_params_flat.view(
                1 + num_extra, batch_size, num_frames, self.out_dim)
            primary = cam_params_view[0]
            extra = cam_params_view[1:]
            return [{'primary': primary, 'extra': extra}]
        return [cam_params_flat]


def _apply_camera_activation(raw_camera: torch.Tensor) -> torch.Tensor:
    """Keep the quaternion real part non-negative and the field of view positive."""
    translation = raw_camera[..., :3]
    quaternion = raw_camera[..., 3:7]
    real_part = quaternion[..., 3:4]
    quaternion = torch.where(real_part < 0, -quaternion, quaternion)
    fov = F.relu(raw_camera[..., 7:]) + 0.01
    return torch.cat([translation, quaternion, fov], dim=-1)


__all__ = ['CameraHead']
