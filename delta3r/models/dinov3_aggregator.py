from functools import partial
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple
import torch
import torch.nn.init
from torch import Tensor, nn
from delta3r.models.layers.dinov3 import (
    DinoV3FDAAttention,
    DinoV3PostFDAResidual,
    DinoV3LayerScale,
    DinoV3Mlp,
    DinoV3PatchEmbed,
    DinoV3RMSNorm,
    DinoV3RopePositionEmbedding,
    DinoV3SelfAttentionBlock,
    DinoV3SelfAttention,
    MagiCausalDinoV3SelfAttention,
    DinoV3SwiGLUFFN,
)

_RESNET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
_RESNET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)
_FFN_LAYER_DICT = {
    "mlp": DinoV3Mlp,
    "swiglu": DinoV3SwiGLUFFN,
    "swiglu32": partial(DinoV3SwiGLUFFN, align_to=32),
    "swiglu64": partial(DinoV3SwiGLUFFN, align_to=64),
    "swiglu128": partial(DinoV3SwiGLUFFN, align_to=128),
}
_NORM_LAYER_DICT = {
    "layernorm": partial(nn.LayerNorm, eps=1e-06),
    "layernormbf16": partial(nn.LayerNorm, eps=1e-05),
    "rmsnorm": DinoV3RMSNorm,
}
_DTYPE_DICT = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def _named_apply(
    fn,
    module: nn.Module,
    name: str = "",
    depth_first: bool = True,
    include_root: bool = False,
) -> nn.Module:
    if not depth_first and include_root:
        fn(module=module, name=name)
    for child_name, child_module in module.named_children():
        child_qualified_name = ".".join((name, child_name)) if name else child_name
        _named_apply(
            fn=fn,
            module=child_module,
            name=child_qualified_name,
            depth_first=depth_first,
            include_root=True,
        )
    if depth_first and include_root:
        fn(module=module, name=name)
    return module


def _init_weights_vit(module: nn.Module, name: str = "") -> None:
    if isinstance(module, nn.Linear):
        torch.nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
        if hasattr(module, "bias_mask") and module.bias_mask is not None:
            o = module.out_features
            module.bias_mask.fill_(1)
            module.bias_mask[o // 3 : 2 * o // 3].fill_(0)
    if isinstance(module, nn.LayerNorm):
        module.reset_parameters()
    if isinstance(module, DinoV3LayerScale):
        module.reset_parameters()
    if isinstance(module, DinoV3PatchEmbed):
        module.reset_parameters()
    if isinstance(module, DinoV3RMSNorm):
        module.reset_parameters()


class DinoV3VisionTransformer(nn.Module):
    def __init__(
        self,
        *,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        pos_embed_rope_base: float = 100.0,
        pos_embed_rope_min_period: Optional[float] = None,
        pos_embed_rope_max_period: Optional[float] = None,
        pos_embed_rope_normalize_coords: Literal["min", "max", "separate"] = "separate",
        pos_embed_rope_shift_coords: Optional[float] = None,
        pos_embed_rope_jitter_coords: Optional[float] = None,
        pos_embed_rope_rescale_coords: Optional[float] = None,
        pos_embed_rope_dtype: str = "bf16",
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        ffn_ratio: float = 4.0,
        qkv_bias: bool = True,
        layerscale_init: Optional[float] = None,
        norm_layer: str = "layernorm",
        ffn_layer: str = "mlp",
        ffn_bias: bool = True,
        proj_bias: bool = True,
        n_storage_tokens: int = 0,
        mask_k_bias: bool = False,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        norm_layer_cls = _NORM_LAYER_DICT[norm_layer]
        self.patch_embed = DinoV3PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            flatten_embedding=False,
        )
        self.cls_token = nn.Parameter(torch.empty(1, 1, embed_dim, device=device))
        self.n_storage_tokens = n_storage_tokens
        if self.n_storage_tokens > 0:
            self.storage_tokens = nn.Parameter(
                torch.empty(1, n_storage_tokens, embed_dim, device=device)
            )
        self.rope_embed = DinoV3RopePositionEmbedding(
            embed_dim=embed_dim,
            num_heads=num_heads,
            base=pos_embed_rope_base,
            min_period=pos_embed_rope_min_period,
            max_period=pos_embed_rope_max_period,
            normalize_coords=pos_embed_rope_normalize_coords,
            shift_coords=pos_embed_rope_shift_coords,
            jitter_coords=pos_embed_rope_jitter_coords,
            rescale_coords=pos_embed_rope_rescale_coords,
            dtype=_DTYPE_DICT[pos_embed_rope_dtype],
            device=device,
        )
        ffn_layer_cls = _FFN_LAYER_DICT[ffn_layer]
        ffn_ratio_sequence = [ffn_ratio] * depth
        blocks_list = [
            DinoV3SelfAttentionBlock(
                dim=embed_dim,
                num_heads=num_heads,
                ffn_ratio=ffn_ratio_sequence[i],
                qkv_bias=qkv_bias,
                proj_bias=proj_bias,
                ffn_bias=ffn_bias,
                norm_layer=norm_layer_cls,
                act_layer=nn.GELU,
                ffn_layer=ffn_layer_cls,
                init_values=layerscale_init,
                mask_k_bias=mask_k_bias,
                device=device,
            )
            for i in range(depth)
        ]
        self.blocks = nn.ModuleList(blocks_list)
        self.norm = norm_layer_cls(embed_dim)
        # Kept for strict loading of the DINOv3 encoder weights.
        self.mask_token = nn.Parameter(torch.empty(1, embed_dim, device=device))

    def init_weights(self) -> None:
        self.rope_embed._init_weights()
        nn.init.normal_(self.cls_token, std=0.02)
        if self.n_storage_tokens > 0:
            nn.init.normal_(self.storage_tokens, std=0.02)
        nn.init.zeros_(self.mask_token)
        _named_apply(_init_weights_vit, self)

    def forward(self, images: Tensor) -> Dict[str, Tensor]:
        x = self.patch_embed(images)
        B, H, W, _ = x.shape
        x = x.flatten(1, 2)
        cls_token = self.cls_token
        if self.n_storage_tokens > 0:
            storage_tokens = self.storage_tokens
        else:
            storage_tokens = torch.empty(
                1,
                0,
                cls_token.shape[-1],
                dtype=cls_token.dtype,
                device=cls_token.device,
            )
        x = torch.cat(
            [cls_token.expand(B, -1, -1), storage_tokens.expand(B, -1, -1), x], dim=1
        )
        for block in self.blocks:
            x = block(x, self.rope_embed(H=H, W=W))
        x = self.norm(x)
        # Window retrieval uses the pre-fusion CLS descriptor.
        return {
            "x_norm_clstoken": x[:, 0],
            "x_norm_patchtokens": x[:, self.n_storage_tokens + 1 :],
        }


def _build_dinov3_large_encoder(
    patch_size: int, embed_dim: int
) -> DinoV3VisionTransformer:
    model = DinoV3VisionTransformer(
        img_size=224,
        patch_size=patch_size,
        in_chans=3,
        pos_embed_rope_base=100,
        pos_embed_rope_normalize_coords="max",
        pos_embed_rope_dtype="fp32",
        embed_dim=embed_dim,
        depth=24,
        num_heads=16,
        ffn_ratio=4,
        qkv_bias=True,
        layerscale_init=1e-05,
        norm_layer="layernormbf16",
        ffn_layer="mlp",
        ffn_bias=True,
        proj_bias=True,
        n_storage_tokens=4,
        mask_k_bias=True,
    )
    model.init_weights()
    return model


def _slice_expand_and_flatten(
    token_tensor: Tensor, batch_size: int, num_frames: int
) -> Tensor:
    first_frame_token = token_tensor[:, 0:1].expand(
        batch_size, 1, *token_tensor.shape[2:]
    )
    other_frame_tokens = token_tensor[:, 1:].expand(
        batch_size, num_frames - 1, *token_tensor.shape[2:]
    )
    tokens = torch.cat([first_frame_token, other_frame_tokens], dim=1)
    return tokens.view(batch_size * num_frames, *tokens.shape[2:])


def _select_frame_token(
    token_tensor: Tensor, batch_size: int, past_frame_idx: int
) -> Tensor:
    idx = 0 if int(past_frame_idx) == 0 else 1
    tok = token_tensor[:, idx : idx + 1].expand(batch_size, 1, *token_tensor.shape[2:])
    return tok.reshape(batch_size, *token_tensor.shape[2:])


class DinoV3Aggregator(nn.Module):
    def __init__(
        self,
        patch_size: int = 16,
        embed_dim: int = 1024,
        depth: int = 24,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        num_register_tokens: int = 16,
        register_attention_block_indices: Sequence[int] = (2, 6, 9, 14, 20),
        cached_layer_indices: Tuple[int, ...] = (4, 11, 17, 23),
        causal_type: Optional[str] = None,
        window_size: int = 0,
        sink_first_chunk: bool = True,
        sink_first_n_chunks: int = 1,
        block_sink_tokens: int = 0,
        block_sink_special_tokens: bool = False,
        fda_attention_block_indices: Sequence[int] = (),
        fda_kwargs: Optional[Dict[str, Any]] = None,
        post_fda: bool = False,
        post_fda_block_indices: Optional[Sequence[int]] = None,
        post_fda_residual_scale_init: float = 0.001,
    ) -> None:
        super().__init__()
        self._fda_block_indices: Tuple[int, ...] = tuple(
            sorted({int(i) for i in fda_attention_block_indices})
            if fda_attention_block_indices
            else ()
        )
        for idx in self._fda_block_indices:
            if idx < 0 or idx >= depth:
                raise ValueError(
                    f"fda_attention_block_indices contains invalid block index {idx} (depth={depth})"
                )
        _reg_set = {int(i) for i in register_attention_block_indices}
        self.post_fda = bool(post_fda)
        self._requested_post_fda_block_indices = (
            None
            if post_fda_block_indices is None
            else tuple(sorted({int(i) for i in post_fda_block_indices}))
        )
        if self._requested_post_fda_block_indices is not None:
            for idx in self._requested_post_fda_block_indices:
                if idx < 0 or idx >= depth:
                    raise ValueError(
                        f"post_fda_block_indices contains invalid block index {idx} (depth={depth})"
                    )
        _overlap = sorted(_reg_set.intersection(self._fda_block_indices))
        if _overlap:
            raise ValueError(
                f"fda_attention_block_indices and register_attention_block_indices must be mutually exclusive; got overlapping indices {_overlap}."
            )
        if (self._fda_block_indices or self.post_fda) and causal_type != "magi_causal":
            raise ValueError(
                f"fda_attention_block_indices requires causal_type='magi_causal' (FDA is a cross-frame causal recurrence and must not be mixed with bi-directional inter-frame attention); got causal_type={causal_type!r}."
            )
        self._fda_kwargs: Dict[str, Any] = dict(fda_kwargs or {})
        attn_class = DinoV3SelfAttention
        if causal_type not in (None, "magi_causal"):
            raise ValueError(
                f"DinoV3Aggregator only supports causal_type in (None, 'magi_causal'); got {causal_type!r}."
            )
        self.causal_window_size: int = int(window_size)
        self.causal_sink_first_chunk: bool = bool(sink_first_chunk)
        self.causal_sink_first_n_chunks: int = int(sink_first_n_chunks)
        if self.causal_sink_first_n_chunks < 0:
            raise ValueError(
                f"sink_first_n_chunks must be non-negative, got {self.causal_sink_first_n_chunks}."
            )
        self.causal_block_sink_tokens: int = int(block_sink_tokens)
        self.causal_block_sink_special: bool = bool(block_sink_special_tokens)
        self._use_magi_causal: bool = causal_type == "magi_causal"
        inter_attn_class = (
            MagiCausalDinoV3SelfAttention if self._use_magi_causal else attn_class
        )
        self.patch_embed = _build_dinov3_large_encoder(
            patch_size=patch_size, embed_dim=embed_dim
        )
        self.rope_embed = DinoV3RopePositionEmbedding(
            embed_dim=embed_dim,
            num_heads=num_heads,
            base=100,
            normalize_coords="max",
            dtype=torch.float32,
        )
        self.frame_blocks = nn.ModuleList(
            [
                DinoV3SelfAttentionBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    ffn_ratio=mlp_ratio,
                    qkv_bias=True,
                    proj_bias=True,
                    ffn_bias=True,
                    ffn_layer=DinoV3Mlp,
                    init_values=1e-05,
                    use_qk_norm=True,
                    mask_k_bias=True,
                    attn_class=attn_class,
                )
                for _ in range(depth)
            ]
        )
        self.inter_frame_blocks = nn.ModuleList(
            [
                DinoV3SelfAttentionBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    ffn_ratio=mlp_ratio,
                    qkv_bias=True,
                    proj_bias=True,
                    ffn_bias=True,
                    ffn_layer=DinoV3Mlp,
                    init_values=1e-05,
                    use_qk_norm=True,
                    mask_k_bias=True,
                    attn_class=inter_attn_class,
                )
                for i in range(depth)
            ]
        )
        for idx in self._fda_block_indices:
            self.inter_frame_blocks[idx] = DinoV3SelfAttentionBlock(
                dim=embed_dim,
                num_heads=num_heads,
                ffn_ratio=mlp_ratio,
                qkv_bias=True,
                proj_bias=True,
                ffn_bias=True,
                ffn_layer=DinoV3Mlp,
                init_values=1e-05,
                use_qk_norm=True,
                mask_k_bias=False,
                attn_class=DinoV3FDAAttention,
                attn_extra_kwargs=self._fda_kwargs,
            )
        self.depth = depth
        self.patch_size = patch_size
        self.cached_layer_indices = set(cached_layer_indices)
        self.camera_token = nn.Parameter(torch.empty(1, 2, 1, embed_dim))
        self.register_token = nn.Parameter(
            torch.empty(1, 2, num_register_tokens, embed_dim)
        )
        self.patch_token_start = 1 + num_register_tokens
        for idx in register_attention_block_indices:
            if idx < 0 or idx >= depth:
                raise ValueError(
                    f"register_attention_block_indices contains invalid block index {idx}"
                )
        self.inter_frame_attention_types: List[str] = []
        for i in range(depth):
            if i in _reg_set:
                self.inter_frame_attention_types.append("register")
            else:
                self.inter_frame_attention_types.append("global")
        for idx in self._fda_block_indices:
            self.inter_frame_attention_types[idx] = "fda"
        eligible_post_fda_indices = tuple(
            (
                idx
                for idx, attention_type in enumerate(self.inter_frame_attention_types)
                if attention_type in ("global",)
            )
        )
        if not self.post_fda:
            self._post_fda_block_indices = ()
        elif self._requested_post_fda_block_indices is None:
            self._post_fda_block_indices = eligible_post_fda_indices
        else:
            invalid_post_fda = sorted(
                set(self._requested_post_fda_block_indices)
                - set(eligible_post_fda_indices)
            )
            if invalid_post_fda:
                details = {
                    idx: self.inter_frame_attention_types[idx]
                    for idx in invalid_post_fda
                }
                raise ValueError(
                    f"post_fda_block_indices may only select global blocks; invalid selections: {details}"
                )
            self._post_fda_block_indices = self._requested_post_fda_block_indices
        self.post_fda_blocks = nn.ModuleDict(
            {
                str(idx): DinoV3PostFDAResidual(
                    dim=embed_dim,
                    num_heads=num_heads,
                    residual_scale_init=float(post_fda_residual_scale_init),
                    fda_kwargs=self._fda_kwargs,
                )
                for idx in self._post_fda_block_indices
            }
        )
        for name, value in (
            ("_resnet_mean", _RESNET_MEAN),
            ("_resnet_std", _RESNET_STD),
        ):
            self.register_buffer(
                name, torch.FloatTensor(value).view(1, 1, 3, 1, 1), persistent=False
            )
        self.init_weights()

    def init_weights(self) -> None:
        nn.init.normal_(self.camera_token, std=0.001)
        nn.init.normal_(self.register_token, std=0.001)

    def forward(
        self,
        images: Tensor,
        *,
        kv_cache_list: Optional[List[Dict[str, Tensor]]] = None,
        past_frame_idx: Optional[int] = None,
        fda_state_list: Optional[list] = None,
        prefill_state: Optional[dict] = None,
        detach_streaming_state: bool = True,
        parallel=None,
    ) -> Tuple[List[Optional[Tensor]], int]:
        batch_size, num_frames, num_channels, height, width = images.shape
        if num_channels != 3:
            raise ValueError(f"Expected 3 input channels, got {num_channels}")
        if height % self.patch_size != 0 or width % self.patch_size != 0:
            raise ValueError(
                f"Input H and W must both be divisible by patch_size={self.patch_size}, got H={height}, W={width}"
            )
        shard = parallel.shard(num_frames) if parallel is not None else None
        if shard is not None:
            if any(x is not None for x in (kv_cache_list, past_frame_idx, fda_state_list, prefill_state)):
                raise ValueError("Frame sharding requires a complete training clip")
            images = shard.split(images)
            num_frames = shard.local
        images = (images - self._resnet_mean) / self._resnet_std
        images = images.view(batch_size * num_frames, num_channels, height, width)
        streaming_frame = past_frame_idx is not None and num_frames == 1
        if streaming_frame:
            camera_token = _select_frame_token(
                self.camera_token, batch_size, past_frame_idx
            )
        else:
            camera_token = _slice_expand_and_flatten(
                self.camera_token, batch_size, num_frames
            )
        if streaming_frame:
            register_token = _select_frame_token(
                self.register_token, batch_size, past_frame_idx
            )
        else:
            register_token = _slice_expand_and_flatten(
                self.register_token, batch_size, num_frames
            )
        if shard is not None and shard.start:
            # The learned first-frame token belongs only to global frame zero.
            camera_token = self.camera_token[:, 1:].expand(batch_size, num_frames, -1, -1).flatten(0, 1)
            register_token = self.register_token[:, 1:].expand(batch_size, num_frames, -1, -1).flatten(0, 1)
        with torch.amp.autocast(images.device.type, dtype=torch.bfloat16):
            patch_tokens = self.patch_embed(images)["x_norm_patchtokens"]
        tokens = torch.cat([camera_token, register_token, patch_tokens], dim=1)
        _, num_tokens, embed_dim = tokens.shape
        patch_grid_size = (height // self.patch_size, width // self.patch_size)
        with torch.no_grad():
            rope_sin, rope_cos = self.rope_embed(
                H=patch_grid_size[0], W=patch_grid_size[1]
            )
            frame_rope = (
                rope_sin.to(device=patch_tokens.device, dtype=torch.float32),
                rope_cos.to(device=patch_tokens.device, dtype=torch.float32),
            )
        outputs: List[Optional[Tensor]] = []
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for block_idx in range(self.depth):
                tokens, frame_tokens = self._run_frame_block(
                    tokens,
                    batch_size,
                    num_frames,
                    num_tokens,
                    embed_dim,
                    block_idx,
                    frame_rope,
                )
                # FDA carries state between consecutive frame groups. Reassemble
                # in temporal order and sum local consumers' gradients on return.
                recurrent = shard is not None and self.inter_frame_attention_types[block_idx] == "fda"
                tokens = self._run_inter_frame_attention_block(
                    shard.gather(frame_tokens, replicated=False) if recurrent else tokens,
                    batch_size,
                    shard.frames if recurrent else num_frames,
                    num_tokens,
                    embed_dim,
                    block_idx,
                    self.inter_frame_attention_types[block_idx],
                    shard=shard,
                    kv_cache_list=kv_cache_list,
                    fda_state_list=fda_state_list,
                    prefill_state=prefill_state,
                    detach_streaming_state=detach_streaming_state,
                    past_frame_idx=past_frame_idx,
                )
                if recurrent:
                    tokens = shard.split(tokens)
                if block_idx in self.cached_layer_indices:
                    features = torch.cat([frame_tokens, tokens], dim=-1)
                    outputs.append(shard.gather(features) if shard is not None else features)
                else:
                    outputs.append(None)
        return outputs, self.patch_token_start

    def _run_frame_block(
        self,
        tokens: Tensor,
        batch_size: int,
        num_frames: int,
        num_tokens: int,
        embed_dim: int,
        block_idx: int,
        rope_sincos: Tuple[Tensor, Tensor],
    ) -> Tuple[Tensor, Tensor]:
        tokens = tokens.view(batch_size * num_frames, num_tokens, embed_dim)
        tokens = self.frame_blocks[block_idx](tokens, rope_sincos)
        return (tokens, tokens.view(batch_size, num_frames, num_tokens, embed_dim))

    def _build_inter_causal_kwargs(
        self,
        attention_type: str,
        num_tokens: int,
    ) -> Optional[Dict[str, Any]]:
        if not self._use_magi_causal:
            return None
        if self.causal_block_sink_special:
            if attention_type == "register":
                resolved_bst = 0
            else:
                resolved_bst = int(self.patch_token_start)
        else:
            resolved_bst = int(self.causal_block_sink_tokens)
        base = {
            "window_size": self.causal_window_size,
            "sink_first_chunk": bool(self.causal_sink_first_chunk),
            "sink_first_n_chunks": int(self.causal_sink_first_n_chunks),
            "block_sink_tokens": resolved_bst,
        }
        if attention_type == "global":
            base["chunk_seq_length"] = int(num_tokens)
            base["k_chunk_seq_length"] = int(num_tokens)
            return base
        if attention_type == "register":
            P_s = int(self.patch_token_start)
            base["chunk_seq_length"] = P_s
            base["k_chunk_seq_length"] = P_s
            return base
        raise ValueError(f"Unknown inter-frame attention type: {attention_type}")

    def _run_inter_frame_attention_block(
        self,
        tokens: Tensor,
        batch_size: int,
        num_frames: int,
        num_tokens: int,
        embed_dim: int,
        block_idx: int,
        attention_type: str,
        *,
        kv_cache_list: Optional[list] = None,
        fda_state_list: Optional[list] = None,
        prefill_state: Optional[dict] = None,
        detach_streaming_state: bool = True,
        past_frame_idx: Optional[int] = None,
        shard=None,
    ) -> Tensor:
        streaming_kv = kv_cache_list is not None
        tokens = tokens.reshape(batch_size, num_frames, num_tokens, embed_dim)
        if attention_type in ("fda", "post_fda"):
            tokens = tokens.reshape(batch_size, num_frames * num_tokens, embed_dim)
            is_post_fda = attention_type == "post_fda"
            block = (
                self.post_fda_blocks[str(block_idx)]
                if is_post_fda
                else self.inter_frame_blocks[block_idx]
            )
            if prefill_state is not None:
                state = None
                for frame_idx in range(num_frames):
                    frame_tokens_i = tokens[
                        :, frame_idx * num_tokens : (frame_idx + 1) * num_tokens
                    ]
                    if state is None:
                        carry, prefix_buffer, conv_state = (None, [], None)
                    else:
                        carry, prefix_buffer, conv_state = state
                    _unused, conv_state, carry, prefix_buffer = block(
                        frame_tokens_i,
                        forward_mode="streaming",
                        tokens_per_frame=int(num_tokens),
                        past_frame_idx=frame_idx,
                        conv_state=conv_state,
                        group_carry_state=carry,
                        prefix_buffer=prefix_buffer,
                        detach_state=True,
                    )
                    state = (carry, prefix_buffer, conv_state)
                prefill_state["fda_state_list"][block_idx] = state
            fda_causal_kw = {
                "tokens_per_frame": int(num_tokens),
            }
            if streaming_kv:
                st = fda_state_list[block_idx] if fda_state_list is not None else None
                if st is None:
                    group_carry_state = None
                    prefix_buffer = []
                    conv_state = None
                else:
                    group_carry_state = st[0]
                    prefix_buffer = st[1] if len(st) > 1 else []
                    conv_state = st[2] if len(st) > 2 else None
                o_cur, conv_state, group_carry_state, prefix_buffer = block(
                    tokens,
                    forward_mode="streaming",
                    tokens_per_frame=int(num_tokens),
                    past_frame_idx=past_frame_idx if past_frame_idx is not None else 0,
                    conv_state=conv_state,
                    group_carry_state=group_carry_state,
                    prefix_buffer=prefix_buffer,
                    detach_state=detach_streaming_state,
                )
                tokens = o_cur
                if fda_state_list is not None:
                    fda_state_list[block_idx] = (
                        group_carry_state,
                        prefix_buffer,
                        conv_state,
                    )
            else:
                tokens = block(tokens, causal_kwargs=fda_causal_kw)
            return tokens.view(batch_size, num_frames, num_tokens, embed_dim)
        if attention_type == "global":
            tokens = tokens.view(batch_size, num_frames * num_tokens, embed_dim)
            causal_kw = self._build_inter_causal_kwargs("global", num_tokens)
            if causal_kw is not None:
                causal_kw = dict(causal_kw, shard=shard)
                causal_kw["detach_cache"] = detach_streaming_state
            if prefill_state is not None:
                from delta3r.models.layers.dinov3.attention import (
                    make_bidir_sink_prefill_cache,
                )

                block = self.inter_frame_blocks[block_idx]
                tokens, k_prefill, v_prefill = block(
                    tokens,
                    None,
                    causal_kwargs=causal_kw,
                    forward_mode="sink_prefill",
                )
                prefill_state["kv_cache_list"][block_idx] = (
                    make_bidir_sink_prefill_cache(
                        k_prefill,
                        v_prefill,
                        sink_frames=num_frames,
                        tokens_per_frame=num_tokens,
                    )
                )
            elif streaming_kv:
                out_kv: Dict[str, Tensor] = {}
                tokens = self.inter_frame_blocks[block_idx](
                    tokens,
                    None,
                    causal_kwargs=causal_kw,
                    kv_cache=kv_cache_list[block_idx],
                    out_kv=out_kv,
                )
                if out_kv:
                    kv_cache_list[block_idx] = out_kv.get(
                        "cache", (out_kv["k"], out_kv["v"])
                    )
            elif causal_kw is not None:
                tokens = self.inter_frame_blocks[block_idx](
                    tokens, None, causal_kwargs=causal_kw
                )
            else:
                tokens = self.inter_frame_blocks[block_idx](tokens, None)
            if block_idx in self._post_fda_block_indices:
                tokens = self._run_inter_frame_attention_block(
                    tokens.view(batch_size, num_frames, num_tokens, embed_dim),
                    batch_size,
                    num_frames,
                    num_tokens,
                    embed_dim,
                    block_idx,
                    "post_fda",
                    fda_state_list=fda_state_list,
                    prefill_state=prefill_state,
                    detach_streaming_state=detach_streaming_state,
                    past_frame_idx=past_frame_idx,
                    kv_cache_list=kv_cache_list,
                )
                return tokens
            return tokens.view(batch_size, num_frames, num_tokens, embed_dim)
        if attention_type != "register":
            raise ValueError(f"Unknown inter-frame attention type: {attention_type}")
        patch_token_start = self.patch_token_start
        camera_and_register_tokens = tokens[:, :, :patch_token_start].reshape(
            batch_size, num_frames * patch_token_start, embed_dim
        )
        patch_tokens = tokens[:, :, patch_token_start:].reshape(
            batch_size, num_frames * (num_tokens - patch_token_start), embed_dim
        )
        causal_kw = self._build_inter_causal_kwargs("register", num_tokens)
        if causal_kw is not None:
            causal_kw = dict(causal_kw, shard=shard)
            causal_kw["detach_cache"] = detach_streaming_state
        if prefill_state is not None:
            from delta3r.models.layers.dinov3.attention import make_bidir_sink_prefill_cache

            block = self.inter_frame_blocks[block_idx]
            camera_and_register_tokens, k_prefill, v_prefill = block(
                camera_and_register_tokens,
                None,
                causal_kwargs=causal_kw,
                forward_mode="sink_prefill",
            )
            prefill_state["kv_cache_list"][block_idx] = make_bidir_sink_prefill_cache(
                k_prefill,
                v_prefill,
                sink_frames=num_frames,
                tokens_per_frame=patch_token_start,
            )
        elif streaming_kv:
            out_kv: Dict[str, Tensor] = {}
            camera_and_register_tokens = self.inter_frame_blocks[block_idx](
                camera_and_register_tokens,
                None,
                causal_kwargs=causal_kw,
                kv_cache=kv_cache_list[block_idx],
                out_kv=out_kv,
            )
            if out_kv:
                kv_cache_list[block_idx] = out_kv.get(
                    "cache", (out_kv["k"], out_kv["v"])
                )
        elif causal_kw is not None:
            camera_and_register_tokens = self.inter_frame_blocks[block_idx](
                camera_and_register_tokens, None, causal_kwargs=causal_kw
            )
        else:
            camera_and_register_tokens = self.inter_frame_blocks[block_idx](
                camera_and_register_tokens, None
            )
        tokens = torch.cat([camera_and_register_tokens, patch_tokens], dim=1)
        camera_and_register_tokens = tokens[:, : num_frames * patch_token_start].view(
            batch_size, num_frames, patch_token_start, embed_dim
        )
        patch_tokens = tokens[:, num_frames * patch_token_start :].view(
            batch_size, num_frames, num_tokens - patch_token_start, embed_dim
        )
        return torch.cat([camera_and_register_tokens, patch_tokens], dim=2)
