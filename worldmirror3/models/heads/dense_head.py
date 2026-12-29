# Adapted from https://github.com/DepthAnything/Depth-Anything-V2
from typing import List, Optional, Tuple, Union
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from wm_common.utils.dpt import ResidualConvUnit, _make_scratch
from wm_common.utils.mlp import MlpFP32
from wm_common.utils.grid import create_uv_grid, position_grid_to_embed


class DPTHead(nn.Module):
    """DPT head for dense depth and confidence prediction."""

    def __init__(self, dim_in: int, patch_size: int = 16, output_dim: int = 2, activation: str = 'exp+expp1', features: int = 256, out_channels: List[int] = [256, 512, 1024, 1024], pos_embed: bool = True, down_ratio: int = 1, intermediate_layer_idx: Optional[List[int]] = None, gradient_checkpoint: bool = False) -> None:
        super(DPTHead, self).__init__()
        self.gradient_checkpoint = gradient_checkpoint
        self.patch_size = patch_size
        self.activation = activation
        self.pos_embed = pos_embed
        self.down_ratio = down_ratio
        self.intermediate_layer_idx = list(
            intermediate_layer_idx) if intermediate_layer_idx is not None else None
        self.norm = nn.LayerNorm(dim_in)
        self.projects = nn.ModuleList([nn.Conv2d(
            in_channels=dim_in, out_channels=oc, kernel_size=1, stride=1, padding=0) for oc in out_channels])
        self.resize_layers = nn.ModuleList([nn.ConvTranspose2d(in_channels=out_channels[0], out_channels=out_channels[0], kernel_size=4, stride=4, padding=0), nn.ConvTranspose2d(
            in_channels=out_channels[1], out_channels=out_channels[1], kernel_size=2, stride=2, padding=0), nn.Identity(), nn.Conv2d(in_channels=out_channels[3], out_channels=out_channels[3], kernel_size=3, stride=2, padding=1)])
        self.scratch = _make_scratch(out_channels, features, expand=False)
        self.scratch.stem_transpose = None
        self.scratch.refinenet1 = _make_fusion_block(features)
        self.scratch.refinenet2 = _make_fusion_block(features)
        self.scratch.refinenet3 = _make_fusion_block(features)
        self.scratch.refinenet4 = _make_fusion_block(features, has_residual=False)
        head_features_1 = features
        head_features_2 = 32
        self.scratch.output_conv1 = nn.Conv2d(
            head_features_1, head_features_1 // 2, kernel_size=3, stride=1, padding=1)
        conv2_in_channels = head_features_1 // 2
        self.scratch.output_conv2 = nn.Sequential(nn.Conv2d(conv2_in_channels, head_features_2, kernel_size=3, stride=1, padding=1), nn.ReLU(
            inplace=True), nn.Conv2d(head_features_2, output_dim, kernel_size=1, stride=1, padding=0))

    def to(self, *args, **kwargs):
        self.norm = self.norm.to(*args, **kwargs)
        self.projects = self.projects.to(*args, **kwargs)
        self.resize_layers = self.resize_layers.to(*args, **kwargs)
        for key in ('layer1_rn', 'layer2_rn', 'layer3_rn', 'layer4_rn', 'refinenet1', 'refinenet2', 'refinenet3', 'refinenet4', 'output_conv1'):
            if not hasattr(self.scratch, key):
                continue
            setattr(self.scratch, key, getattr(self.scratch, key).to(*args, **kwargs))
        args, kwargs = MlpFP32.map_to_args_to_float(args, kwargs)
        self.scratch.output_conv2 = self.scratch.output_conv2.to(*args, **kwargs)
        return self

    def forward(self, token_list: List[torch.Tensor], images: torch.Tensor, patch_start_idx: int, frames_chunk_size: int = 8) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Forward pass with optional frame chunking for memory efficiency."""
        B, S, _, H, W = images.shape
        if frames_chunk_size is None or frames_chunk_size >= S:
            return self._forward_impl(token_list, images, patch_start_idx)
        assert frames_chunk_size > 0
        preds_chunks = []
        conf_chunks = []
        for frame_start in range(0, S, frames_chunk_size):
            frame_end = min(frame_start + frames_chunk_size, S)
            preds, conf = self._forward_impl(
                token_list, images, patch_start_idx, frame_start, frame_end)
            preds_chunks.append(preds)
            conf_chunks.append(conf)
        return (torch.cat(preds_chunks, dim=1), torch.cat(conf_chunks, dim=1))

    def _forward_impl(self, token_list: List[torch.Tensor], images: torch.Tensor, patch_start_idx: int, frame_start: int = None, frame_end: int = None) -> torch.Tensor:
        """Core forward implementation for DPT head."""
        if frame_start is not None and frame_end is not None:
            images = images[:, frame_start:frame_end].contiguous()
        B, S, _, H, W = images.shape
        ph = H // self.patch_size
        pw = W // self.patch_size
        feats = []
        if self.intermediate_layer_idx is not None:
            selected_tokens = [token_list[i] for i in self.intermediate_layer_idx]
        else:
            selected_tokens = token_list
        for proj, resize, tokens in zip(self.projects, self.resize_layers, selected_tokens):
            if tokens is None:
                raise ValueError(
                    f'DPTHead received a None token tensor; the aggregator did not cache one of the requested intermediate layers (intermediate_layer_idx={self.intermediate_layer_idx}).')
            patch_tokens = tokens[:, :, patch_start_idx:]
            if frame_start is not None and frame_end is not None:
                patch_tokens = patch_tokens[:, frame_start:frame_end]
            if patch_tokens.device != images.device:
                patch_tokens = patch_tokens.to(images.device)
            n_patches = patch_tokens.shape[2]
            patch_tokens = patch_tokens.reshape(B * S, n_patches, patch_tokens.shape[-1])
            patch_tokens = self.norm(patch_tokens)
            feat = patch_tokens.permute(0, 2, 1).reshape(B * S, patch_tokens.shape[-1], ph, pw)
            feat = proj(feat)
            if self.pos_embed:
                feat = self._apply_pos_embed(feat, W, H)
            feat = resize(feat)
            feats.append(feat)
        def upsample(t):
            size = (int(ph * self.patch_size / self.down_ratio), int(pw * self.patch_size / self.down_ratio))
            return custom_interpolate(t, size=size, mode='bilinear', align_corners=True)

        if self.gradient_checkpoint and self.training and torch.is_grad_enabled():
            fused = checkpoint(self.scratch_forward, feats, use_reentrant=False)
            fused = checkpoint(upsample, fused, use_reentrant=False)
        else:
            fused = upsample(self.scratch_forward(feats))
        if self.pos_embed:
            fused = self._apply_pos_embed(fused, W, H)
        out = self.scratch.output_conv2(fused.float().contiguous())
        preds, conf = self.activate_head(out, activation=self.activation)
        preds = preds.reshape(B, S, *preds.shape[1:])
        conf = conf.reshape(B, S, *conf.shape[1:])
        return (preds, conf)

    def _apply_pos_embed(self, x: torch.Tensor, W: int, H: int, ratio: float = 0.1) -> torch.Tensor:
        """Apply positional embedding to tensor x."""
        patch_w = x.shape[-1]
        patch_h = x.shape[-2]
        pos_embed = create_uv_grid(patch_w, patch_h, aspect_ratio=W /
                                   H, dtype=x.dtype, device=x.device)
        pos_embed = position_grid_to_embed(pos_embed, x.shape[1])
        pos_embed = pos_embed * ratio
        pos_embed = pos_embed.permute(2, 0, 1)[None].expand(x.shape[0], -1, -1, -1)
        return x + pos_embed.to(x.dtype)

    def scratch_forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        """Forward pass through the fusion blocks."""
        layer_1, layer_2, layer_3, layer_4 = features
        layer_1_rn = self.scratch.layer1_rn(layer_1)
        layer_2_rn = self.scratch.layer2_rn(layer_2)
        layer_3_rn = self.scratch.layer3_rn(layer_3)
        layer_4_rn = self.scratch.layer4_rn(layer_4)
        out = self.scratch.refinenet4(layer_4_rn, size=layer_3_rn.shape[2:])
        del layer_4_rn, layer_4
        out = self.scratch.refinenet3(out, layer_3_rn, size=layer_2_rn.shape[2:])
        del layer_3_rn, layer_3
        out = self.scratch.refinenet2(out, layer_2_rn, size=layer_1_rn.shape[2:])
        del layer_2_rn, layer_2
        out = self.scratch.refinenet1(out, layer_1_rn)
        del layer_1_rn, layer_1
        out = self.scratch.output_conv1(out)
        return out

    def activate_head(self, out_head, activation='exp+expp1'):
        """Decode positive depth and confidence using the checkpoint's activations."""
        if activation != 'exp+expp1':
            raise ValueError('WorldMirror3 uses exp+expp1 depth/confidence activation')
        feat = out_head.permute(0, 2, 3, 1)
        return torch.exp(feat[..., :-1]), 1 + feat[..., -1].exp()


def _make_fusion_block(features: int, size: int = None, has_residual: bool = True, groups: int = 1) -> nn.Module:
    return FeatureFusionBlock(features, nn.ReLU(inplace=True), deconv=False, bn=False, expand=False, align_corners=True, size=size, has_residual=has_residual, groups=groups)


class FeatureFusionBlock(nn.Module):
    """Feature fusion block."""

    def __init__(self, features, activation, deconv=False, bn=False, expand=False, align_corners=True, size=None, has_residual=True, groups=1):
        super(FeatureFusionBlock, self).__init__()
        self.deconv = deconv
        self.align_corners = align_corners
        self.groups = groups
        self.expand = expand
        out_features = features
        if self.expand:
            out_features = features // 2
        self.out_conv = nn.Conv2d(features, out_features, kernel_size=1,
                                  stride=1, padding=0, bias=True, groups=self.groups)
        if has_residual:
            self.resConfUnit1 = ResidualConvUnit(features, activation, bn, groups=self.groups)
        self.has_residual = has_residual
        self.resConfUnit2 = ResidualConvUnit(features, activation, bn, groups=self.groups)
        self.skip_add = nn.quantized.FloatFunctional()
        self.size = size

    def forward(self, *xs, size=None):
        output = xs[0]
        if self.has_residual:
            res = self.resConfUnit1(xs[1])
            output = self.skip_add.add(output, res)
        output = self.resConfUnit2(output)
        if size is None and self.size is None:
            modifier = {'scale_factor': 2}
        elif size is None:
            modifier = {'size': self.size}
        else:
            modifier = {'size': size}
        output = custom_interpolate(output, **modifier, mode='bilinear',
                                    align_corners=self.align_corners)
        output = self.out_conv(output)
        return output


def custom_interpolate(x: torch.Tensor, size: Tuple[int, int] = None, scale_factor: float = None, mode: str = 'bilinear', align_corners: bool = True) -> torch.Tensor:
    """Bilinear interpolation that splits the batch when the output exceeds the int32 index limit."""
    if size is None:
        size = (int(x.shape[-2] * scale_factor), int(x.shape[-1] * scale_factor))
    INT_MAX = 1610612736
    input_elements = size[0] * size[1] * x.shape[0] * x.shape[1]
    if input_elements > INT_MAX:
        num_chunks = input_elements // INT_MAX + 1
        out = x.new_empty((x.shape[0], x.shape[1], size[0], size[1]))
        chunk_size = (x.shape[0] + num_chunks - 1) // num_chunks
        for start in range(0, x.shape[0], chunk_size):
            end = min(start + chunk_size, x.shape[0])
            chunk = x[start:end]
            out[start:end] = nn.functional.interpolate(
                chunk, size=size, mode=mode, align_corners=align_corners)
            del chunk
        return out
    else:
        return nn.functional.interpolate(x, size=size, mode=mode, align_corners=align_corners)
