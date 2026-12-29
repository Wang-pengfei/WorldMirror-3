from typing import Callable, Optional
from torch import Tensor, nn
from .attention import DinoV3SelfAttention
from .ffn import DinoV3Mlp
from .layer_scale import DinoV3LayerScale


class DinoV3SelfAttentionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_ratio: float = 4.0,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        ffn_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        init_values: Optional[float] = None,
        act_layer: Callable[..., nn.Module] = nn.GELU,
        norm_layer: Callable[..., nn.Module] = nn.LayerNorm,
        attn_class: Callable[..., nn.Module] = DinoV3SelfAttention,
        ffn_layer: Callable[..., nn.Module] = DinoV3Mlp,
        mask_k_bias: bool = False,
        use_qk_norm: bool = False,
        attn_extra_kwargs: Optional[dict] = None,
        device=None,
    ) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        attn_kwargs = dict(
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
            mask_k_bias=mask_k_bias,
            use_qk_norm=use_qk_norm,
            device=device,
        )
        if attn_extra_kwargs:
            attn_kwargs.update(attn_extra_kwargs)
        self.attn = attn_class(dim, **attn_kwargs)
        self.ls1 = (
            DinoV3LayerScale(dim, init_values=init_values, device=device)
            if init_values
            else nn.Identity()
        )
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * ffn_ratio)
        self.mlp = ffn_layer(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
            bias=ffn_bias,
            device=device,
        )
        self.ls2 = (
            DinoV3LayerScale(dim, init_values=init_values, device=device)
            if init_values
            else nn.Identity()
        )
        self._supports_recurrent_state = hasattr(self.attn, "fda")

    def forward(
        self,
        x: Tensor,
        rope=None,
        causal_kwargs=None,
        kv_cache=None,
        out_kv=None,
        forward_mode=None,
        **streaming_kwargs,
    ):
        if forward_mode == "streaming":
            return self.forward_streaming(x, **streaming_kwargs)
        if streaming_kwargs:
            raise TypeError(f"Unexpected arguments: {sorted(streaming_kwargs)}")
        if forward_mode == "sink_prefill":
            if kv_cache is not None or out_kv is not None:
                raise ValueError("sink_prefill exports its own cache")
            k, v = self.attn.project_kv_for_cache(self.norm1(x), rope=rope, detach=True)
            return self.forward(x, rope, causal_kwargs=causal_kwargs), k, v
        if forward_mode is not None:
            raise ValueError(f"Unsupported forward_mode={forward_mode!r}")

        if kv_cache is not None or out_kv is not None:
            delta = self.attn(
                self.norm1(x),
                rope=rope,
                causal_kwargs=causal_kwargs,
                kv_cache=kv_cache,
                out_kv=out_kv,
            )
        else:
            delta = self.attn(self.norm1(x), rope=rope, causal_kwargs=causal_kwargs)
        x = x + self.ls1(delta)
        return x + self.ls2(self.mlp(self.norm2(x)))

    def forward_streaming(
        self,
        x: Tensor,
        *,
        tokens_per_frame: int,
        past_frame_idx: int = 0,
        conv_state: Optional[tuple] = None,
        group_carry_state: Optional[Tensor] = None,
        prefix_buffer: Optional[list] = None,
        detach_state: bool = True,
    ):
        assert self._supports_recurrent_state, (
            "DinoV3SelfAttentionBlock.forward_streaming requires a FDA attention submodule (self.attn.fda); only FDA inter-frame blocks stream."
        )
        x_attn_raw, conv_state, group_carry_state, prefix_buffer = (
            self.attn.forward_streaming(
                self.norm1(x),
                tokens_per_frame=tokens_per_frame,
                past_frame_idx=past_frame_idx,
                conv_state=conv_state,
                group_carry_state=group_carry_state,
                prefix_buffer=prefix_buffer,
                detach_state=detach_state,
            )
        )
        x_attn = x + self.ls1(x_attn_raw)
        x_ffn = x_attn + self.ls2(self.mlp(self.norm2(x_attn)))
        return (x_ffn, conv_state, group_carry_state, prefix_buffer)
