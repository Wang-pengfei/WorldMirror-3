"""DINOv3-style scene-token aggregator."""
from functools import partial
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union
import torch
import torch.nn.init
from torch import Tensor, nn
from worldmirror3.models.layers.dinov3 import DinoV3LayerScale, DinoV3Mlp, DinoV3PatchEmbed, DinoV3RMSNorm, DinoV3RopePositionEmbedding, DinoV3SelfAttentionBlock, DinoV3SelfAttention, DinoV3SwiGLUFFN
from worldmirror3.models.layers import PatchEmbed_Mlp
_RESNET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
_RESNET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)
_FFN_LAYER_DICT = {'mlp': DinoV3Mlp, 'swiglu': DinoV3SwiGLUFFN, 'swiglu32': partial(DinoV3SwiGLUFFN, align_to=32), 'swiglu64': partial(
    DinoV3SwiGLUFFN, align_to=64), 'swiglu128': partial(DinoV3SwiGLUFFN, align_to=128)}
_NORM_LAYER_DICT = {'layernorm': partial(
    nn.LayerNorm, eps=1e-06), 'layernormbf16': partial(nn.LayerNorm, eps=1e-05), 'rmsnorm': DinoV3RMSNorm}
_DTYPE_DICT = {'fp32': torch.float32, 'fp16': torch.float16, 'bf16': torch.bfloat16}


def _named_apply(fn, module: nn.Module, name: str = '', depth_first: bool = True, include_root: bool = False) -> nn.Module:
    """Recursively call ``fn(module=..., name=...)`` on ``module`` and its children."""
    if not depth_first and include_root:
        fn(module=module, name=name)
    for child_name, child_module in module.named_children():
        child_qualified_name = '.'.join((name, child_name)) if name else child_name
        _named_apply(fn=fn, module=child_module, name=child_qualified_name,
                     depth_first=depth_first, include_root=True)
    if depth_first and include_root:
        fn(module=module, name=name)
    return module


def _init_weights_vit(module: nn.Module, name: str = '') -> None:
    """Default DINOv3-style weight initialization."""
    if isinstance(module, nn.Linear):
        torch.nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
        if hasattr(module, 'bias_mask') and module.bias_mask is not None:
            o = module.out_features
            module.bias_mask.fill_(1)
            module.bias_mask[o // 3:2 * o // 3].fill_(0)
    if isinstance(module, nn.LayerNorm):
        module.reset_parameters()
    if isinstance(module, DinoV3LayerScale):
        module.reset_parameters()
    if isinstance(module, DinoV3PatchEmbed):
        module.reset_parameters()
    if isinstance(module, DinoV3RMSNorm):
        module.reset_parameters()


class DinoV3VisionTransformer(nn.Module):
    """DINOv3-style vision transformer that produces normalized patch tokens."""

    def __init__(self, *, img_size: int = 224, patch_size: int = 16, in_chans: int = 3, pos_embed_rope_base: float = 100.0, pos_embed_rope_min_period: Optional[float] = None, pos_embed_rope_max_period: Optional[float] = None, pos_embed_rope_normalize_coords: Literal['min', 'max', 'separate'] = 'separate', pos_embed_rope_shift_coords: Optional[float] = None, pos_embed_rope_jitter_coords: Optional[float] = None, pos_embed_rope_rescale_coords: Optional[float] = None, pos_embed_rope_dtype: str = 'bf16', embed_dim: int = 768, depth: int = 12, num_heads: int = 12, ffn_ratio: float = 4.0, qkv_bias: bool = True, drop_path_rate: float = 0.0, layerscale_init: Optional[float] = None, norm_layer: str = 'layernorm', ffn_layer: str = 'mlp', ffn_bias: bool = True, proj_bias: bool = True, n_storage_tokens: int = 0, mask_k_bias: bool = False, untie_cls_and_patch_norms: bool = False, untie_global_and_local_cls_norm: bool = False, device: Optional[torch.device] = None, **ignored_kwargs: Any) -> None:
        super().__init__()
        del ignored_kwargs
        norm_layer_cls = _NORM_LAYER_DICT[norm_layer]
        self.num_features = self.embed_dim = embed_dim
        self.n_blocks = depth
        self.num_heads = num_heads
        self.patch_size = patch_size
        self.patch_embed = DinoV3PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim, flatten_embedding=False)
        self.cls_token = nn.Parameter(torch.empty(1, 1, embed_dim, device=device))
        self.n_storage_tokens = n_storage_tokens
        if self.n_storage_tokens > 0:
            self.storage_tokens = nn.Parameter(torch.empty(
                1, n_storage_tokens, embed_dim, device=device))
        self.rope_embed = DinoV3RopePositionEmbedding(embed_dim=embed_dim, num_heads=num_heads, base=pos_embed_rope_base, min_period=pos_embed_rope_min_period, max_period=pos_embed_rope_max_period, normalize_coords=pos_embed_rope_normalize_coords,
                                                      shift_coords=pos_embed_rope_shift_coords, jitter_coords=pos_embed_rope_jitter_coords, rescale_coords=pos_embed_rope_rescale_coords, dtype=_DTYPE_DICT[pos_embed_rope_dtype], device=device)
        ffn_layer_cls = _FFN_LAYER_DICT[ffn_layer]
        ffn_ratio_sequence = [ffn_ratio] * depth
        blocks_list = [DinoV3SelfAttentionBlock(dim=embed_dim, num_heads=num_heads, ffn_ratio=ffn_ratio_sequence[i], qkv_bias=qkv_bias, proj_bias=proj_bias, ffn_bias=ffn_bias, drop_path=drop_path_rate,
                                                norm_layer=norm_layer_cls, act_layer=nn.GELU, ffn_layer=ffn_layer_cls, init_values=layerscale_init, mask_k_bias=mask_k_bias, device=device) for i in range(depth)]
        self.chunked_blocks = False
        self.blocks = nn.ModuleList(blocks_list)
        self.norm = norm_layer_cls(embed_dim)
        self.untie_cls_and_patch_norms = untie_cls_and_patch_norms
        if untie_cls_and_patch_norms:
            self.cls_norm = norm_layer_cls(embed_dim)
        else:
            self.cls_norm = None
        self.untie_global_and_local_cls_norm = untie_global_and_local_cls_norm
        if untie_global_and_local_cls_norm:
            self.local_cls_norm = norm_layer_cls(embed_dim)
        else:
            self.local_cls_norm = None
        self.head = nn.Identity()
        self.mask_token = nn.Parameter(torch.empty(1, embed_dim, device=device))

    def init_weights(self) -> None:
        self.rope_embed._init_weights()
        nn.init.normal_(self.cls_token, std=0.02)
        if self.n_storage_tokens > 0:
            nn.init.normal_(self.storage_tokens, std=0.02)
        nn.init.zeros_(self.mask_token)
        _named_apply(_init_weights_vit, self)

    def prepare_tokens_with_masks(self, x: Tensor, masks: Optional[Tensor] = None) -> Tuple[Tensor, Tuple[int, int]]:
        x = self.patch_embed(x)
        B, H, W, _ = x.shape
        x = x.flatten(1, 2)
        if masks is not None:
            x = torch.where(masks.unsqueeze(-1), self.mask_token.to(x.dtype).unsqueeze(0), x)
            cls_token = self.cls_token
        else:
            cls_token = self.cls_token + 0 * self.mask_token
        if self.n_storage_tokens > 0:
            storage_tokens = self.storage_tokens
        else:
            storage_tokens = torch.empty(
                1, 0, cls_token.shape[-1], dtype=cls_token.dtype, device=cls_token.device)
        x = torch.cat([cls_token.expand(B, -1, -1), storage_tokens.expand(B, -1, -1), x], dim=1)
        return (x, (H, W))

    def forward_features_list(self, x_list: List[Tensor], masks_list: List[Optional[Tensor]]) -> List[Dict[str, Tensor]]:
        x: List[Tensor] = []
        grid_sizes: List[Tuple[int, int]] = []
        for images, masks in zip(x_list, masks_list):
            tokens, grid_size = self.prepare_tokens_with_masks(images, masks)
            x.append(tokens)
            grid_sizes.append(grid_size)
        for blk in self.blocks:
            if self.rope_embed is not None:
                rope_sincos = [self.rope_embed(H=H, W=W) for H, W in grid_sizes]
            else:
                rope_sincos = [None for _ in grid_sizes]
            x = blk(x, rope_sincos)
        output: List[Dict[str, Tensor]] = []
        for xi, masks in zip(x, masks_list):
            if self.untie_cls_and_patch_norms or self.untie_global_and_local_cls_norm:
                if self.untie_cls_and_patch_norms:
                    x_norm_cls_reg = self.cls_norm(xi[:, :self.n_storage_tokens + 1])
                else:
                    x_norm_cls_reg = self.norm(xi[:, :self.n_storage_tokens + 1])
                x_norm_patch = self.norm(xi[:, self.n_storage_tokens + 1:])
            else:
                x_norm = self.norm(xi)
                x_norm_cls_reg = x_norm[:, :self.n_storage_tokens + 1]
                x_norm_patch = x_norm[:, self.n_storage_tokens + 1:]
            output.append({'x_norm_clstoken': x_norm_cls_reg[:, 0], 'x_storage_tokens': x_norm_cls_reg[:,
                          1:], 'x_norm_patchtokens': x_norm_patch, 'x_prenorm': xi, 'masks': masks})
        return output

    def forward_features(self, x: Union[Tensor, List[Tensor]], masks: Optional[Tensor] = None):
        if isinstance(x, torch.Tensor):
            return self.forward_features_list([x], [masks])[0]
        return self.forward_features_list(x, masks)

    def forward(self, x):
        return self.forward_features(x)


def _build_dinov3_large_encoder(patch_size: int, embed_dim: int) -> DinoV3VisionTransformer:
    """Build the DINOv3-Large patch encoder used by the aggregator."""
    model = DinoV3VisionTransformer(img_size=224, patch_size=patch_size, in_chans=3, pos_embed_rope_base=100, pos_embed_rope_normalize_coords='max', pos_embed_rope_dtype='fp32', embed_dim=embed_dim, depth=24,
                                    num_heads=16, ffn_ratio=4, qkv_bias=True, drop_path_rate=0.0, layerscale_init=1e-05, norm_layer='layernormbf16', ffn_layer='mlp', ffn_bias=True, proj_bias=True, n_storage_tokens=4, mask_k_bias=True)
    model.init_weights()
    return model


def expand_and_flatten_special_tokens(token_tensor: Tensor, batch_size: int, num_frames: int) -> Tensor:
    """Expand (1, 2, X, C) special tokens to (B * S, X, C).

    Position 0 is used for the first frame and position 1 for the remaining frames.
    """
    first_frame_token = token_tensor[:, 0:1].expand(batch_size, 1, *token_tensor.shape[2:])
    other_frame_tokens = token_tensor[:, 1:].expand(
        batch_size, num_frames - 1, *token_tensor.shape[2:])
    tokens = torch.cat([first_frame_token, other_frame_tokens], dim=1)
    return tokens.view(batch_size * num_frames, *tokens.shape[2:])


class DinoV3Aggregator(nn.Module):
    """Alternating-attention scene-token aggregator over a sequence of frames.

    Each layer applies frame attention followed by inter-frame attention. The
    inter-frame step is global, register-only, K/V-pooled or, in serial layers,
    windowed attention along space-filling-curve orders of the patch tokens.
    """

    def __init__(self, patch_size: int = 16, embed_dim: int = 1024, depth: int = 24, num_heads: int = 16, mlp_ratio: float = 4.0, num_register_tokens: int = 16, register_attention_block_indices: Sequence[int] = (2, 6, 9, 14, 20), cached_layer_indices: Tuple[int, ...] = (4, 11, 17, 23), eval_keep_cached_indices: Optional[Sequence[int]] = None, register_attn_mode: Literal['register', 'ds4_conv'] = 'register', ds4_conv_kernel: Tuple[int, int] = (2, 2), extra_cam_token_idxs: Optional[Sequence[int]] = None, enable_cond: bool = False, cond_methods: Sequence[str] = ('token', 'pow3r', 'token'), img_size: int = 224, enable_serial_attn: bool = False, serial_layers: Sequence[int] = (), serial_update_layers: Sequence[int] = (15, 19), serial_patch_size=512, serial_include_prefix_kv: bool = False, serial_register_see_patch: bool = False, serial_prefix_kv_scope: str = 'all', serial_replaces_inter_frame: bool = True, separate_camera_condition_tokens: bool = False, intr_cond_dim: int = 4, patch_encoder_gradient_checkpoint: bool = False, gradient_checkpoint: bool = False, serial_gradient_checkpoint: bool = False) -> None:
        super().__init__()
        self.patch_encoder_gradient_checkpoint = bool(patch_encoder_gradient_checkpoint)
        self.gradient_checkpoint = bool(gradient_checkpoint)
        self.serial_gradient_checkpoint = bool(serial_gradient_checkpoint)
        self.enable_serial_attn = bool(enable_serial_attn)
        self.serial_layers = tuple(sorted({int(i) for i in serial_layers}))
        self.serial_update_layers = tuple(sorted({int(i) for i in serial_update_layers}))
        if isinstance(serial_patch_size, (int, float)):
            window = int(serial_patch_size)
            self._serial_ps_by_update_layer = {int(i): window for i in self.serial_update_layers}
        elif isinstance(serial_patch_size, dict):
            self._serial_ps_by_update_layer = {int(k): int(v) for k, v in serial_patch_size.items()}
            missing = [i for i in self.serial_update_layers if i not in self._serial_ps_by_update_layer]
            if missing:
                raise ValueError(
                    f'serial_patch_size dict missing entries for update layers {missing}; got keys {sorted(self._serial_ps_by_update_layer.keys())}.')
        else:
            windows = [int(v) for v in serial_patch_size]
            if len(windows) != len(self.serial_update_layers):
                raise ValueError(
                    f'serial_patch_size sequence length {len(windows)} != number of serial_update_layers ({len(self.serial_update_layers)}). Provide one window size per update layer (sorted asc).')
            self._serial_ps_by_update_layer = {
                int(i): windows[j] for j, i in enumerate(self.serial_update_layers)}
        self.serial_patch_size = max(self._serial_ps_by_update_layer.values()) if self._serial_ps_by_update_layer else int(
            serial_patch_size) if isinstance(serial_patch_size, (int, float)) else 0
        self.serial_include_prefix_kv = bool(serial_include_prefix_kv)
        self.serial_register_see_patch = bool(serial_register_see_patch)
        valid_prefix_kv_scopes = ('all', 'camera_ray', 'camera_only')
        if serial_prefix_kv_scope not in valid_prefix_kv_scopes:
            raise ValueError(
                f'serial_prefix_kv_scope must be one of {valid_prefix_kv_scopes}, got {serial_prefix_kv_scope!r}')
        self.serial_prefix_kv_scope = str(serial_prefix_kv_scope)
        self.serial_replaces_inter_frame = bool(serial_replaces_inter_frame)
        self.separate_camera_condition_tokens = bool(separate_camera_condition_tokens)
        if self.separate_camera_condition_tokens and (not bool(enable_cond)):
            raise ValueError('separate_camera_condition_tokens=True requires enable_cond=True.')
        if int(intr_cond_dim) not in (2, 4):
            raise ValueError(f'intr_cond_dim must be 2 or 4, got {intr_cond_dim}.')
        self.intr_cond_dim = int(intr_cond_dim)
        self._serial_provider = None
        if register_attn_mode not in ('register', 'ds4_conv'):
            raise ValueError(
                f"register_attn_mode must be 'register' or 'ds4_conv', got {register_attn_mode!r}")
        self.register_attn_mode = register_attn_mode
        self.ds4_conv_kernel = (int(ds4_conv_kernel[0]), int(ds4_conv_kernel[1]))
        attn_class = DinoV3SelfAttention
        self.enable_cond = bool(enable_cond)
        self.cond_methods: Tuple[str, str, str] = tuple(cond_methods)
        if self.enable_cond:
            if len(self.cond_methods) != 3:
                raise ValueError(
                    f'cond_methods must have exactly three entries (pose, depth, ray); got {self.cond_methods!r}')
            if self.cond_methods[0] != 'token':
                raise NotImplementedError(
                    f"pose conditioning method {self.cond_methods[0]!r} is not implemented; expected 'token'.")
            if self.cond_methods[1] != 'pow3r':
                raise NotImplementedError(
                    f"depth conditioning method {self.cond_methods[1]!r} is not implemented; expected 'pow3r'.")
            if self.cond_methods[2] != 'token':
                raise NotImplementedError(
                    f"ray conditioning method {self.cond_methods[2]!r} is not implemented; expected 'token'.")
        self._extra_cam_token_idxs: Tuple[int, ...] = tuple(
            sorted({int(i) for i in extra_cam_token_idxs}) if extra_cam_token_idxs else ())
        for idx in self._extra_cam_token_idxs:
            if idx < 0 or idx >= depth:
                raise ValueError(
                    f'extra_cam_token_idxs contains invalid block index {idx} (depth={depth})')
        self.patch_embed = _build_dinov3_large_encoder(patch_size=patch_size, embed_dim=embed_dim)
        self.rope_embed = DinoV3RopePositionEmbedding(
            embed_dim=embed_dim, num_heads=num_heads, base=100, normalize_coords='max', dtype=torch.float32)
        self.frame_blocks = nn.ModuleList([DinoV3SelfAttentionBlock(dim=embed_dim, num_heads=num_heads, ffn_ratio=mlp_ratio, qkv_bias=True, proj_bias=True,
                                          ffn_bias=True, ffn_layer=DinoV3Mlp, init_values=1e-05, use_qk_norm=True, mask_k_bias=True, attn_class=attn_class) for _ in range(depth)])
        self.inter_frame_blocks = nn.ModuleList([DinoV3SelfAttentionBlock(dim=embed_dim, num_heads=num_heads, ffn_ratio=mlp_ratio, qkv_bias=True, proj_bias=True, ffn_bias=True, ffn_layer=DinoV3Mlp, init_values=1e-05, use_qk_norm=True, mask_k_bias=True, kv_mean_pool_kernel_k=self.ds4_conv_kernel if register_attn_mode ==
                                                'ds4_conv' and i in register_attention_block_indices else None, kv_mean_pool_kernel_v=self.ds4_conv_kernel if register_attn_mode == 'ds4_conv' and i in register_attention_block_indices else None, attn_class=attn_class) for i in range(depth)])
        # Inter-frame blocks may be called via forward_serial / forward_register_cross,
        # bypassing Module.__call__; mark them so FSDP auto-wrap skips wrapping them.
        for blk in self.inter_frame_blocks:
            setattr(blk, '_fsdp_unsafe_to_wrap', True)
        self.depth = depth
        self.patch_size = patch_size
        self.cached_layer_indices = set(cached_layer_indices)
        self.eval_keep_cached_indices = set(
            (int(i) for i in eval_keep_cached_indices)) if eval_keep_cached_indices is not None else None
        self.camera_token = nn.Parameter(torch.empty(1, 2, 1, embed_dim))
        self.register_token = nn.Parameter(torch.empty(1, 2, num_register_tokens, embed_dim))
        if self.separate_camera_condition_tokens:
            self.pose_cond_null_token = nn.Parameter(torch.empty(1, 2, 1, embed_dim))
            self.intr_cond_null_token = nn.Parameter(torch.empty(1, 2, 1, embed_dim))
        prediction_query_count = 1
        if self.separate_camera_condition_tokens:
            self.patch_token_start = prediction_query_count + num_register_tokens + 2
        else:
            self.patch_token_start = 1 + num_register_tokens + (1 if self.enable_cond else 0)
        prediction_query_indices = (0,)
        if self.serial_prefix_kv_scope == 'all':
            self._serial_prefix_kv_indices: Optional[Tuple[int, ...]] = None
        elif self.serial_prefix_kv_scope == 'camera_only':
            self._serial_prefix_kv_indices = prediction_query_indices if self.separate_camera_condition_tokens else (
                0,)
        elif self.separate_camera_condition_tokens:
            self._serial_prefix_kv_indices = (
                *prediction_query_indices, self.patch_token_start - 2, self.patch_token_start - 1)
        elif self.enable_cond:
            self._serial_prefix_kv_indices = (0, self.patch_token_start - 1)
        else:
            self._serial_prefix_kv_indices = (0,)
        if self.enable_cond:
            self.pose_embed = nn.Sequential(
                nn.Linear(7, embed_dim, bias=True), nn.SiLU(), nn.Linear(embed_dim, embed_dim, bias=True))
            self.depth_embed = PatchEmbed_Mlp(
                img_size=img_size, patch_size=patch_size, in_chans=1, embed_dim=embed_dim)
            self.ray_embed = nn.Sequential(nn.Linear(
                self.intr_cond_dim, embed_dim, bias=True), nn.SiLU(), nn.Linear(embed_dim, embed_dim, bias=True))
        self.inter_frame_attention_types: List[str] = ['global'] * depth
        for idx in register_attention_block_indices:
            if idx < 0 or idx >= depth:
                raise ValueError(
                    f'register_attention_block_indices contains invalid block index {idx}')
            if register_attn_mode == 'register':
                self.inter_frame_attention_types[idx] = 'register'
            else:
                self.inter_frame_attention_types[idx] = 'global_kv_pool'
        for name, value in (('_resnet_mean', _RESNET_MEAN), ('_resnet_std', _RESNET_STD)):
            self.register_buffer(name, torch.FloatTensor(
                value).view(1, 1, 3, 1, 1), persistent=False)
        self.init_weights()

    def init_weights(self) -> None:
        self.rope_embed._init_weights()
        _named_apply(_init_weights_vit, self.frame_blocks)
        _named_apply(_init_weights_vit, self.inter_frame_blocks)
        nn.init.normal_(self.camera_token, std=0.001)
        nn.init.normal_(self.register_token, std=0.001)
        if getattr(self, 'separate_camera_condition_tokens', False):
            nn.init.normal_(self.pose_cond_null_token, std=0.001)
            nn.init.normal_(self.intr_cond_null_token, std=0.001)
        if getattr(self, 'enable_cond', False):
            _named_apply(_init_weights_vit, self.pose_embed)
            _named_apply(_init_weights_vit, self.depth_embed)
            _named_apply(_init_weights_vit, self.ray_embed)

    def set_serial_provider(self, provider) -> None:
        """Register the callable that builds serialization orders from cached layers."""
        if self.enable_serial_attn:
            missing = [i for i in self.serial_update_layers if i not in self.cached_layer_indices]
            if missing:
                raise ValueError(
                    f'serial_update_layers must be a subset of cached_layer_indices; {missing} are not cached (cached={sorted(self.cached_layer_indices)}).')
        self._serial_provider = provider

    def forward(
        self,
        images: Tensor,
        priors: Optional[Tuple[Optional[Tensor], Optional[Tensor], Optional[Tensor]]] = None,
        cond_flags: Optional[Sequence[int]] = None,
        return_aux: bool = False,
        camera_cache: Optional[dict] = None,
        shard=None,
    ):
        """Aggregate tokens for ``images`` of shape ``[B, S, 3, H, W]`` in ``[0, 1]``.

        Optional ``priors=(depth_prior, ray_prior, pose_prior)`` and
        ``cond_flags=[pose_flag, depth_flag, intr_flag]`` enable geometric prior
        conditioning while falling back to learned null tokens when absent.

        Returns ``(outputs, patch_token_start, extra_cam_tokens)`` where ``outputs``
        holds the concatenated frame/inter-frame tokens of each cached layer
        (``None`` elsewhere).
        """
        from torch.utils.checkpoint import checkpoint as grad_checkpoint

        if shard is not None:
            images = shard.split(images)
            if priors is not None:
                priors = tuple(shard.split(p) if p is not None else None for p in priors)
        batch_size, num_frames, num_channels, height, width = images.shape
        if num_channels != 3 or height % self.patch_size or width % self.patch_size:
            raise ValueError('Expected RGB images with dimensions divisible by patch_size')
        images = (images - self._resnet_mean) / self._resnet_std
        images_5d = images
        images = images.view(batch_size * num_frames, num_channels, height, width)

        use_amp = images.device.type == 'cuda'
        depth_prior = ray_prior = pose_prior = None
        if priors is not None:
            depth_prior, ray_prior, pose_prior = priors
        flags = tuple(int(f) for f in cond_flags) if cond_flags is not None else (0, 0, 0)

        def special(token):
            # The anchor belongs to the first global frame, not each shard.
            if shard is not None and shard.start:
                return token[:, 1].expand(batch_size * num_frames, -1, -1)
            return expand_and_flatten_special_tokens(token, batch_size, num_frames)

        camera_token = special(self.camera_token)
        pose_condition_token = intr_condition_token = None
        if self.enable_cond and flags[0] == 1 and pose_prior is not None:
            pose_condition_token = self.pose_embed(
                pose_prior.reshape(batch_size * num_frames, -1).to(dtype=camera_token.dtype)
            ).unsqueeze(1)
        elif self.separate_camera_condition_tokens:
            pose_condition_token = special(self.pose_cond_null_token)

        if self.enable_cond and flags[2] == 1 and ray_prior is not None:
            intr_condition_token = self.ray_embed(
                ray_prior.reshape(batch_size * num_frames, -1).to(dtype=camera_token.dtype)
            ).unsqueeze(1)
        elif self.separate_camera_condition_tokens:
            intr_condition_token = special(self.intr_cond_null_token)

        register_token = special(self.register_token)
        with torch.amp.autocast('cuda', enabled=use_amp, dtype=torch.bfloat16):
            if self.training and self.patch_encoder_gradient_checkpoint:
                patch_tokens = grad_checkpoint(
                    lambda inp: self.patch_embed(inp)['x_norm_patchtokens'],
                    images,
                    use_reentrant=False,
                )
            else:
                patch_tokens = self.patch_embed(images)
        if isinstance(patch_tokens, dict):
            patch_tokens = patch_tokens['x_norm_patchtokens']
        if self.enable_cond and flags[1] == 1 and depth_prior is not None:
            depth_feat = self.depth_embed(
                depth_prior.reshape(batch_size * num_frames, 1, height, width).to(dtype=patch_tokens.dtype)
            )
            patch_tokens = patch_tokens + depth_feat
        if self.separate_camera_condition_tokens:
            prefix = [camera_token, register_token, pose_condition_token, intr_condition_token]
        else:
            prefix = [camera_token if pose_condition_token is None else pose_condition_token, register_token]
            if self.enable_cond:
                prefix.append(torch.zeros_like(camera_token) if intr_condition_token is None else intr_condition_token)
        tokens = torch.cat([*prefix, patch_tokens], dim=1)
        _, num_tokens, embed_dim = tokens.shape
        patch_grid_size = (height // self.patch_size, width // self.patch_size)
        with torch.no_grad():
            rope_sin, rope_cos = self.rope_embed(H=patch_grid_size[0], W=patch_grid_size[1])
            frame_rope = (rope_sin.to(device=patch_tokens.device, dtype=torch.float32),
                          rope_cos.to(device=patch_tokens.device, dtype=torch.float32))
        # torch.cat already copied the patch features into tokens. A full Dense
        # sequence can otherwise keep several GiB alive across all blocks.
        del patch_tokens
        outputs: List[Optional[Tensor]] = []
        extra_cam_tokens: List[Tensor] = []
        extra_idx_set = set(self._extra_cam_token_idxs)
        inter_rope = None
        serial_orders = None
        serial_order_idx = 0
        if self.serial_update_layers and self._serial_ps_by_update_layer:
            serial_window = self._serial_ps_by_update_layer[self.serial_update_layers[0]]
        else:
            serial_window = self.serial_patch_size
        serial_active = self.enable_serial_attn and self._serial_provider is not None and (
            len(self.serial_layers) > 0)
        # Validation also runs under no_grad, but its loss still needs the auxiliary layers.
        inference = not self.training and not torch.is_grad_enabled()
        offload_cached = shard is None and inference and not return_aux and self.eval_keep_cached_indices is not None
        with torch.amp.autocast('cuda', enabled=use_amp, dtype=torch.bfloat16):
            for block_idx in range(self.depth):
                if self.training and self.gradient_checkpoint:
                    tokens = grad_checkpoint(
                        lambda t, idx=block_idx: self._run_frame_block(
                            t, batch_size, num_frames, num_tokens, embed_dim, idx, frame_rope)[0],
                        tokens,
                        use_reentrant=False,
                    )
                    frame_tokens = tokens.view(batch_size, num_frames, num_tokens, embed_dim)
                else:
                    tokens, frame_tokens = self._run_frame_block(
                        tokens, batch_size, num_frames, num_tokens, embed_dim, block_idx, frame_rope)
                use_serial = serial_active and self.serial_replaces_inter_frame and (serial_orders is not None) and (
                    len(serial_orders) > 0) and (block_idx in self.serial_layers)
                if use_serial:
                    if inference and block_idx in self.cached_layer_indices and frame_tokens.untyped_storage().data_ptr() == tokens.untyped_storage().data_ptr():
                        frame_tokens = frame_tokens.clone()
                    block = self.inter_frame_blocks[block_idx]
                    order, inverse = serial_orders[serial_order_idx % len(serial_orders)]
                    serial_order_idx += 1

                    def _serial_step(t, _blk=block, _idx=block_idx, _o=order, _inv=inverse, _win=serial_window):
                        if self.serial_register_see_patch:
                            t = t.view(batch_size, num_frames, num_tokens, embed_dim)
                            t = _blk.forward_register_cross(t, patch_start=self.patch_token_start, shard=shard)
                        else:
                            t = self._run_inter_frame_attention_block(
                                t, batch_size, num_frames, num_tokens, embed_dim, _idx, 'register',
                                patch_height=patch_grid_size[0], patch_width=patch_grid_size[1], inter_rope=inter_rope, shard=shard)
                        t = t.view(batch_size, num_frames, num_tokens, embed_dim)
                        return _blk.forward_serial(
                            t, order=_o, inverse=_inv, patch_size=_win,
                            patch_start=self.patch_token_start,
                            include_prefix_kv=self.serial_include_prefix_kv,
                            prefix_kv_indices=self._serial_prefix_kv_indices, shard=shard)

                    if self.training and (self.serial_gradient_checkpoint or self.gradient_checkpoint):
                        tokens = grad_checkpoint(_serial_step, tokens, use_reentrant=False)
                    else:
                        tokens = _serial_step(tokens)
                else:
                    if self.training and self.gradient_checkpoint:
                        tokens = grad_checkpoint(
                            lambda t, idx=block_idx: self._run_inter_frame_attention_block(
                                t, batch_size, num_frames, num_tokens, embed_dim, idx,
                                self.inter_frame_attention_types[idx],
                                patch_height=patch_grid_size[0], patch_width=patch_grid_size[1], inter_rope=inter_rope, shard=shard),
                            tokens,
                            use_reentrant=False,
                        )
                    else:
                        tokens = self._run_inter_frame_attention_block(
                            tokens, batch_size, num_frames, num_tokens, embed_dim, block_idx,
                            self.inter_frame_attention_types[block_idx],
                            patch_height=patch_grid_size[0], patch_width=patch_grid_size[1], inter_rope=inter_rope, shard=shard)
                cached_payload = None
                keep_cached = True
                if block_idx in self.cached_layer_indices:
                    keep_cached = not offload_cached or block_idx in self.eval_keep_cached_indices
                    if keep_cached:
                        cached_payload = torch.cat([frame_tokens, tokens], dim=-1)
                        if offload_cached:
                            outputs.append(cached_payload.detach().cpu())
                        else:
                            outputs.append(cached_payload)
                    else:
                        outputs.append(None)
                else:
                    outputs.append(None)
                    keep_cached = False
                if serial_active and block_idx in self.serial_update_layers:
                    if cached_payload is not None:
                        new_orders = self._serial_provider(
                            cached_payload, images_5d, (patch_grid_size[0], patch_grid_size[1]), block_idx,
                            camera_cache=camera_cache, shard=shard)
                    else:
                        new_orders = self._serial_provider(
                            None, images_5d, (patch_grid_size[0], patch_grid_size[1]), block_idx, frame_tokens=frame_tokens, tokens=tokens)
                    if new_orders is not None and len(new_orders) > 0:
                        serial_orders = new_orders
                    else:
                        serial_orders = None
                    serial_order_idx = 0
                    serial_window = self._serial_ps_by_update_layer.get(
                        int(block_idx), serial_window)
                if block_idx in extra_idx_set:
                    prefix_concat = torch.cat(
                        [frame_tokens[:, :, :self.patch_token_start], tokens[:, :, :self.patch_token_start]], dim=-1)
                    extra_cam_tokens.append(prefix_concat)
                del frame_tokens
                # Drop the GPU copy before the next block once it has been offloaded.
                if cached_payload is not None and (not keep_cached or offload_cached):
                    cached_payload = None
        extra_payload: Optional[List[Tensor]] = extra_cam_tokens if len(
            extra_cam_tokens) > 0 else None
        return (outputs, self.patch_token_start, extra_payload)

    def _run_frame_block(self, tokens: Tensor, batch_size: int, num_frames: int, num_tokens: int, embed_dim: int, block_idx: int, rope_sincos: Tuple[Tensor, Tensor]) -> Tuple[Tensor, Tensor]:
        tokens = tokens.view(batch_size * num_frames, num_tokens, embed_dim)
        tokens = self.frame_blocks[block_idx](tokens, rope_sincos)
        return (tokens, tokens.view(batch_size, num_frames, num_tokens, embed_dim))

    def _run_inter_frame_attention_block(self, tokens: Tensor, batch_size: int, num_frames: int, num_tokens: int, embed_dim: int, block_idx: int, attention_type: str, *, patch_height: Optional[int] = None, patch_width: Optional[int] = None, inter_rope: Optional[Tuple[Tensor, Tensor]] = None, shard=None) -> Tensor:
        tokens = tokens.view(batch_size, num_frames, num_tokens, embed_dim)
        if attention_type == 'global':
            tokens = tokens.view(batch_size, num_frames * num_tokens, embed_dim)
            attend = partial(shard.attention, tokens_per_frame=num_tokens, global_block=True) if shard else None
            tokens = self.inter_frame_blocks[block_idx](tokens, inter_rope, attention_fn=attend)
            return tokens.view(batch_size, num_frames, num_tokens, embed_dim)
        if attention_type == 'global_kv_pool':
            if shard is not None:
                raise ValueError("SP/CP supports the released register/global attention layout, not KV pooling")
            assert patch_height is not None and patch_width is not None, 'global_kv_pool inter-frame attention requires patch_height and patch_width to be supplied by the caller'
            tokens = tokens.view(batch_size, num_frames * num_tokens, embed_dim)
            kv_kwargs = dict(num_special_tokens=self.patch_token_start,
                             patch_height=int(patch_height), patch_width=int(patch_width))
            tokens = self.inter_frame_blocks[block_idx](
                tokens, inter_rope, kv_mean_pool_kwargs=kv_kwargs)
            return tokens.view(batch_size, num_frames, num_tokens, embed_dim)
        if attention_type != 'register':
            raise ValueError(f'Unknown inter-frame attention type: {attention_type}')
        patch_token_start = self.patch_token_start
        camera_and_register_tokens = tokens[:, :, :patch_token_start].reshape(
            batch_size, num_frames * patch_token_start, embed_dim)
        patch_tokens = tokens[:, :, patch_token_start:].reshape(
            batch_size, num_frames * (num_tokens - patch_token_start), embed_dim)
        attend = partial(shard.attention, tokens_per_frame=patch_token_start) if shard else None
        camera_and_register_tokens = self.inter_frame_blocks[block_idx](
            camera_and_register_tokens, None, attention_fn=attend)
        tokens = torch.cat([camera_and_register_tokens, patch_tokens], dim=1)
        camera_and_register_tokens = tokens[:, :num_frames * patch_token_start].view(
            batch_size, num_frames, patch_token_start, embed_dim)
        patch_tokens = tokens[:, num_frames * patch_token_start:].view(
            batch_size, num_frames, num_tokens - patch_token_start, embed_dim)
        return torch.cat([camera_and_register_tokens, patch_tokens], dim=2)
