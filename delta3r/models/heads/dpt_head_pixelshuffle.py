import math
from typing import List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from delta3r.models.heads.dense_head import FeatureFusionBlock, _make_scratch
from wm_common.utils.grid import create_uv_grid, position_grid_to_embed


def _make_fusion_block_safe(
    features: int, size: int = None, has_residual: bool = True, groups: int = 1
) -> nn.Module:
    return FeatureFusionBlock(
        features,
        nn.ReLU(inplace=False),
        deconv=False,
        bn=False,
        expand=False,
        align_corners=True,
        size=size,
        has_residual=has_residual,
        groups=groups,
    )


class DPTHeadPixelShuffle(nn.Module):

    def __init__(
        self,
        dim_in: int = 2048,
        patch_size: int = 16,
        output_dim: int = 2,
        activation: str = "exp+expp1",
        features: int = 256,
        out_channels: List[int] = (256, 512, 1024, 1024),
        intermediate_layer_idx: List[int] = (4, 11, 17, 23),
        enable_depth_mask: bool = False,
    ) -> None:
        super().__init__()
        if patch_size % 4 != 0:
            raise ValueError(
                f"DPTHeadPixelShuffle expects patch_size divisible by 4 because the fused feature is decoded from 1/4 scale, got patch_size={patch_size}."
            )
        if enable_depth_mask:
            if activation != "exp+expp1+linear":
                raise NotImplementedError(
                    f"DPTHeadPixelShuffle with enable_depth_mask=True only implements activation='exp+expp1+linear'; got activation={activation!r}."
                )
            if output_dim < 3:
                raise ValueError(
                    f"DPTHeadPixelShuffle with enable_depth_mask=True requires output_dim >= 3 (at least one attribute channel + one confidence channel + one mask-logit channel); got output_dim={output_dim}."
                )
        else:
            if activation != "exp+expp1":
                raise NotImplementedError(
                    f"DPTHeadPixelShuffle currently only implements activation='exp+expp1'; got activation={activation!r}."
                )
            if output_dim < 2:
                raise ValueError(
                    f"DPTHeadPixelShuffle requires output_dim >= 2 (at least one attribute channel + one confidence channel); got output_dim={output_dim}."
                )
        self.patch_size = patch_size
        self.intermediate_layer_idx = list(intermediate_layer_idx)
        self.output_dim = output_dim
        self.activation = activation
        self.is_gsdpt = False
        self.enable_depth_mask = enable_depth_mask
        self.enable_normal = False
        self.gradient_checkpoint = False
        self._attr_dim = output_dim - 2 if enable_depth_mask else output_dim - 1
        if self._attr_dim < 1:
            raise ValueError(
                f"DPTHeadPixelShuffle requires at least one attribute channel after reserving conf{(' and mask' if enable_depth_mask else '')} channel(s); got output_dim={output_dim}, enable_depth_mask={enable_depth_mask} -> attr_dim={self._attr_dim}."
            )
        self.final_shuffle_factor = patch_size // 4
        self.norm = nn.LayerNorm(dim_in, eps=1e-05)
        self.projects = nn.ModuleList(
            [
                nn.Conv2d(
                    in_channels=dim_in,
                    out_channels=oc,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                )
                for oc in out_channels
            ]
        )
        self.resize_layers = nn.ModuleList(
            [
                _make_resize_layer(channels=out_channels[0], resize_scale=4.0),
                _make_resize_layer(channels=out_channels[1], resize_scale=2.0),
                _make_resize_layer(channels=out_channels[2], resize_scale=1.0),
                _make_resize_layer(channels=out_channels[3], resize_scale=0.5),
            ]
        )
        self.scratch = _make_scratch(list(out_channels), features, expand=False)
        self.scratch.stem_transpose = None
        self.scratch.refinenet1 = _make_fusion_block_safe(features)
        self.scratch.refinenet2 = _make_fusion_block_safe(features)
        self.scratch.refinenet3 = _make_fusion_block_safe(features)
        self.scratch.refinenet4 = _make_fusion_block_safe(features, has_residual=False)
        self.proj = nn.Conv2d(
            features,
            self.final_shuffle_factor**2 * self._attr_dim,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
        )
        self.proj_conf = nn.Conv2d(
            features,
            self.final_shuffle_factor**2,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
        )
        _init_small_conf_prediction_head(self.proj_conf)
        if self.enable_depth_mask:
            self.proj_mask = nn.Conv2d(
                features,
                self.final_shuffle_factor**2,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=True,
            )
            nn.init.zeros_(self.proj_mask.weight)
            if self.proj_mask.bias is not None:
                nn.init.zeros_(self.proj_mask.bias)
        else:
            self.proj_mask = None
        self.proj_normal = None

    def forward(
        self,
        token_list: List[Optional[torch.Tensor]],
        images: torch.Tensor,
        patch_start_idx: int,
        frames_chunk_size: Optional[int] = 8,
    ):
        if patch_start_idx is None:
            raise ValueError("patch_start_idx is required for DPTHeadPixelShuffle")
        _, num_frames, _, _, _ = images.shape
        if frames_chunk_size is None or frames_chunk_size >= num_frames:
            return self._forward_impl(token_list, images, patch_start_idx)
        if frames_chunk_size <= 0:
            raise ValueError(
                f"frames_chunk_size must be positive, got {frames_chunk_size}"
            )
        depth_chunks: List[torch.Tensor] = []
        conf_chunks: List[torch.Tensor] = []
        mask_chunks: List[torch.Tensor] = [] if self.enable_depth_mask else []
        for frame_start in range(0, num_frames, frames_chunk_size):
            frame_end = min(frame_start + frames_chunk_size, num_frames)
            chunk_out = self._forward_impl(
                token_list, images, patch_start_idx, frame_start, frame_end
            )
            idx = 0
            depth_chunks.append(chunk_out[idx])
            idx += 1
            conf_chunks.append(chunk_out[idx])
            idx += 1
            if self.enable_depth_mask:
                mask_chunks.append(chunk_out[idx])
                idx += 1
        depth_full = torch.cat(depth_chunks, dim=1)
        conf_full = torch.cat(conf_chunks, dim=1)
        outputs: List[torch.Tensor] = [depth_full, conf_full]
        if self.enable_depth_mask:
            outputs.append(torch.cat(mask_chunks, dim=1))
        return tuple(outputs)

    def _forward_impl(
        self,
        token_list: List[Optional[torch.Tensor]],
        images: torch.Tensor,
        patch_start_idx: int,
        frames_start_idx: Optional[int] = None,
        frames_end_idx: Optional[int] = None,
    ):
        if frames_start_idx is not None and frames_end_idx is not None:
            images = images[:, frames_start_idx:frames_end_idx].contiguous()
        batch_size, num_frames, _, height, width = images.shape
        if height % self.patch_size != 0 or width % self.patch_size != 0:
            raise ValueError(
                f"Input H and W must be divisible by patch_size, got H={height}, W={width}, patch_size={self.patch_size}."
            )
        patch_h = height // self.patch_size
        patch_w = width // self.patch_size
        multi_scale_features: List[torch.Tensor] = []
        for feature_idx, layer_idx in enumerate(self.intermediate_layer_idx):
            tokens = token_list[layer_idx]
            if tokens is None:
                raise ValueError(
                    f"Aggregator did not cache layer {layer_idx}, which DPTHeadPixelShuffle needs."
                )
            tokens = tokens[:, :, patch_start_idx:]
            if frames_start_idx is not None and frames_end_idx is not None:
                tokens = tokens[:, frames_start_idx:frames_end_idx]
            if tokens.dtype != torch.float32:
                tokens = tokens.float()
            tokens = tokens.reshape(
                batch_size * num_frames, patch_h * patch_w, tokens.shape[-1]
            )
            tokens = self.norm(tokens)
            tokens = tokens.permute(0, 2, 1).reshape(
                tokens.shape[0], tokens.shape[-1], patch_h, patch_w
            )
            tokens = self.projects[feature_idx](tokens)
            tokens = self._apply_pos_embed(tokens, width, height)
            tokens = self.resize_layers[feature_idx](tokens)
            multi_scale_features.append(tokens)
        fused = self._scratch_forward(multi_scale_features)
        fused = self._apply_pos_embed(fused, width, height)
        depth_logits = self.proj(fused)
        depth_logits = F.pixel_shuffle(depth_logits, self.final_shuffle_factor)
        depth_logits = depth_logits.permute(0, 2, 3, 1)
        conf_logits = self.proj_conf(fused)
        conf_logits = F.pixel_shuffle(conf_logits, self.final_shuffle_factor)
        conf_logits = conf_logits.permute(0, 2, 3, 1).squeeze(-1)
        depth = torch.exp(depth_logits)
        depth_conf = 1.0 + torch.exp(conf_logits)
        depth = depth.view(batch_size, num_frames, *depth.shape[1:])
        depth_conf = depth_conf.view(batch_size, num_frames, *depth_conf.shape[1:])
        outputs: List[torch.Tensor] = [depth, depth_conf]
        if depth.dtype != torch.float32 or depth_conf.dtype != torch.float32:
            raise TypeError(
                f"DPTHeadPixelShuffle outputs must be fp32, got depth={depth.dtype}, conf={depth_conf.dtype}"
            )
        if self.enable_depth_mask:
            assert self.proj_mask is not None
            mask_logits = self.proj_mask(fused)
            mask_logits = F.pixel_shuffle(mask_logits, self.final_shuffle_factor)
            mask_logits = mask_logits.permute(0, 2, 3, 1).squeeze(-1)
            mask_logits = mask_logits.view(
                batch_size, num_frames, *mask_logits.shape[1:]
            )
            if mask_logits.dtype != torch.float32:
                raise TypeError(
                    f"DPTHeadPixelShuffle mask logits must be fp32, got mask={mask_logits.dtype}"
                )
            outputs.append(mask_logits)
        return tuple(outputs) if len(outputs) > 2 else (outputs[0], outputs[1])

    def _apply_pos_embed(
        self, x: torch.Tensor, width: int, height: int, ratio: float = 0.1
    ) -> torch.Tensor:
        patch_w = x.shape[-1]
        patch_h = x.shape[-2]
        pos_embed = create_uv_grid(
            patch_w,
            patch_h,
            aspect_ratio=width / height,
            dtype=x.dtype,
            device=x.device,
        )
        pos_embed = position_grid_to_embed(pos_embed, x.shape[1])
        pos_embed = pos_embed * ratio
        pos_embed = pos_embed.permute(2, 0, 1)[None].expand(x.shape[0], -1, -1, -1)
        return x + pos_embed

    def _scratch_forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        layer_1, layer_2, layer_3, layer_4 = features
        layer_1_rn = self.scratch.layer1_rn(layer_1)
        layer_2_rn = self.scratch.layer2_rn(layer_2)
        layer_3_rn = self.scratch.layer3_rn(layer_3)
        layer_4_rn = self.scratch.layer4_rn(layer_4)
        out = self.scratch.refinenet4(layer_4_rn, size=layer_3_rn.shape[2:])
        out = self.scratch.refinenet3(out, layer_3_rn, size=layer_2_rn.shape[2:])
        out = self.scratch.refinenet2(out, layer_2_rn, size=layer_1_rn.shape[2:])
        return self.scratch.refinenet1(out, layer_1_rn, size=layer_1_rn.shape[2:])


def _make_resize_layer(channels: int, resize_scale: float) -> nn.Module:
    if resize_scale == 1.0:
        return nn.Identity()
    if resize_scale == 0.5:
        return nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=3,
            stride=2,
            padding=1,
        )
    if resize_scale <= 0.0:
        raise ValueError(f"Unsupported resize_scale={resize_scale}")
    upsample_scale = int(resize_scale)
    if float(upsample_scale) != resize_scale:
        raise ValueError(
            f"Non-integer upsample scale not supported, got {resize_scale}"
        )
    return nn.ConvTranspose2d(
        in_channels=channels,
        out_channels=channels,
        kernel_size=upsample_scale,
        stride=upsample_scale,
        padding=0,
    )


def _init_small_conf_prediction_head(proj: nn.Module) -> None:
    if not isinstance(proj, nn.Conv2d):
        raise TypeError(f"Unsupported confidence projection layer: {type(proj)}")
    nn.init.zeros_(proj.weight)
    if proj.bias is None:
        raise ValueError("Small confidence init requires a bias term for proj_conf")
    nn.init.constant_(proj.bias, math.log(1.05 - 1.0))
