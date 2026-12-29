import warnings
from typing import Union, Any, Dict, Optional, Tuple
import torch
from torch import Tensor, nn


class DinoV3FDAAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        mask_k_bias: bool = False,
        use_qk_norm: bool = False,
        device=None,
        head_dim: Optional[int] = None,
        expand_v: float = 1.0,
        use_short_conv: bool = True,
        allow_neg_eigval: bool = False,
        conv_size: int = 4,
        conv_bias: bool = False,
        short_conv_init: str = "default",
        norm_eps: float = 1e-05,
        frames_per_group: int = 16,
        fda_dot_precision: Optional[str] = None,
        safe_gate: bool = True,
        gate_lower_bound: float = -5.0,
    ) -> None:
        super().__init__()
        del (
            qkv_bias,
            proj_bias,
            attn_drop,
            proj_drop,
            mask_k_bias,
            use_qk_norm,
            device,
        )
        if head_dim is None:
            assert dim % num_heads == 0, "dim must be divisible by num_heads"
            head_dim = dim // num_heads
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self._warned_rope_ignored = False
        self.frames_per_group = int(frames_per_group)
        from .fda import FDA

        def _is_pow2(x: int) -> bool:
            return x > 0 and x & x - 1 == 0

        head_v = int(head_dim * expand_v)
        if not (
            self.head_dim >= 16
            and _is_pow2(self.head_dim)
            and (head_v >= 16)
            and _is_pow2(head_v)
        ):
            raise ValueError(
                f"impl='frame_triton' needs head_dim (K) and head_dim*expand_v (V) to be powers of two >= 16; got head_dim={self.head_dim}, expand_v={expand_v} (V={head_v}). Adjust num_heads / head_dim / expand_v."
            )
        self.fda = FDA(
            hidden_size=int(dim),
            expand_v=float(expand_v),
            head_dim=self.head_dim,
            num_heads=self.num_heads,
            tokens_per_frame=1,
            frames_per_group=self.frames_per_group,
            dot_precision=fda_dot_precision,
            use_short_conv=bool(use_short_conv),
            conv_size=int(conv_size),
            conv_bias=bool(conv_bias),
            short_conv_init=str(short_conv_init),
            allow_neg_eigval=bool(allow_neg_eigval),
            norm_eps=float(norm_eps),
            safe_gate=bool(safe_gate),
            gate_lower_bound=float(gate_lower_bound),
        )
        return

    def forward(
        self,
        x: Tensor,
        attn_bias=None,
        rope: Optional[Tuple[Tensor, Tensor]] = None,
        causal_kwargs: Optional[dict] = None,
        initial_state: Optional[Tensor] = None,
        output_final_state: bool = False,
    ) -> "Union[Tensor, Tuple[Tensor, Optional[Tensor], Tensor]]":
        assert attn_bias is None, "DinoV3FDAAttention does not support attn_bias."
        if rope is not None and (not self._warned_rope_ignored):
            warnings.warn(
                "DinoV3FDAAttention ignores `rope`; FDA encodes order through its recurrence / short convolution.",
                stacklevel=2,
            )
            self._warned_rope_ignored = True
        if not causal_kwargs or "tokens_per_frame" not in causal_kwargs:
            raise AssertionError(
                "impl='frame_triton' requires the per-frame token count via causal_kwargs={'tokens_per_frame': N}; the aggregator FDA dispatch supplies it."
            )
        n_per_frame = int(causal_kwargs["tokens_per_frame"])
        y, final_state, _cg = self.fda(
            x,
            tokens_per_frame=n_per_frame,
            frames_per_group=self.frames_per_group,
            output_final_state=output_final_state,
            initial_state=initial_state,
        )
        if output_final_state:
            return (y, final_state, _cg)
        return y

    def forward_streaming(
        self,
        x: Tensor,
        *,
        tokens_per_frame: int,
        past_frame_idx: int = 0,
        conv_state: Optional[
            Tuple[Optional[Tensor], Optional[Tensor], Optional[Tensor]]
        ] = None,
        group_carry_state: Optional[Any] = None,
        prefix_buffer: Optional[list] = None,
        detach_state: bool = True,
    ):
        return self.fda.forward_streaming(
            x,
            tokens_per_frame=tokens_per_frame,
            frames_per_group=self.frames_per_group,
            past_frame_idx=past_frame_idx,
            conv_state=conv_state,
            group_carry_state=group_carry_state,
            prefix_buffer=prefix_buffer,
            detach_state=detach_state,
        )


class DinoV3PostFDAResidual(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        residual_scale_init: float = 0.001,
        fda_kwargs: Optional[Dict[str, object]] = None,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.attn = DinoV3FDAAttention(
            dim=self.dim,
            num_heads=int(num_heads),
            qkv_bias=True,
            proj_bias=True,
            mask_k_bias=False,
            use_qk_norm=True,
            **dict(fda_kwargs or {}),
        )
        self.residual_scale = nn.Parameter(
            torch.tensor([float(residual_scale_init)], dtype=torch.float32)
        )

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        key = prefix + "residual_scale"
        value = state_dict.get(key)
        if isinstance(value, Tensor) and value.numel() == 1:
            state_dict[key] = value.reshape_as(self.residual_scale)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def _norm(self, x: Tensor) -> Tensor:
        return torch.nn.functional.layer_norm(x, (self.dim,))

    def forward(
        self,
        x: Tensor,
        *,
        causal_kwargs: Optional[dict] = None,
        forward_mode: Optional[str] = None,
        **kwargs,
    ) -> Tensor:
        if forward_mode == "streaming":
            return self.forward_streaming(x, **kwargs)
        if forward_mode is not None:
            raise ValueError(f"unsupported forward_mode={forward_mode!r}")
        if kwargs:
            raise TypeError(f"unexpected forward kwargs: {sorted(kwargs)}")
        delta = self.attn(self._norm(x), causal_kwargs=causal_kwargs)
        return x + self.residual_scale.to(delta.dtype) * delta

    def forward_streaming(self, x: Tensor, **kwargs):
        delta, conv_state, group_carry_state, prefix_buffer = (
            self.attn.forward_streaming(self._norm(x), **kwargs)
        )
        out = x + self.residual_scale.to(delta.dtype) * delta
        return (out, conv_state, group_carry_state, prefix_buffer)
