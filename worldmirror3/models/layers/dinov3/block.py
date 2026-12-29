"""Transformer block for the DINOv3-style stack."""
from typing import Callable, List, Optional, Sequence, Tuple, Union
import torch
from torch import Tensor, nn
from .attention import DinoV3SelfAttention
from .ffn import DinoV3Mlp
from .layer_scale import DinoV3LayerScale


class DinoV3SelfAttentionBlock(nn.Module):
    """Pre-norm transformer block with layer scale.

    Besides the standard forward, the block supports serialized window attention
    over patch tokens (:meth:`forward_serial`) and prefix-to-all cross attention
    (:meth:`forward_register_cross`).
    """

    _FFN_ROW_CHUNK: int = 64
    _FFN_SEQ_CHUNK: int = 4096

    def __init__(self, dim: int, num_heads: int, ffn_ratio: float = 4.0, qkv_bias: bool = False, proj_bias: bool = True, ffn_bias: bool = True, drop: float = 0.0, attn_drop: float = 0.0, init_values: Optional[float] = None, drop_path: float = 0.0, act_layer: Callable[..., nn.Module] = nn.GELU, norm_layer: Callable[..., nn.Module] = nn.LayerNorm, attn_class: Callable[..., nn.Module] = DinoV3SelfAttention, ffn_layer: Callable[..., nn.Module] = DinoV3Mlp, mask_k_bias: bool = False, use_qk_norm: bool = False, kv_mean_pool_kernel_k: Optional[Union[int, Tuple[int, int]]] = None, kv_mean_pool_kernel_v: Optional[Union[int, Tuple[int, int]]] = None, kv_mean_pool_compress_norm: bool = True, device=None) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        attn_kwargs = dict(num_heads=num_heads, qkv_bias=qkv_bias, proj_bias=proj_bias, attn_drop=attn_drop,
                           proj_drop=drop, mask_k_bias=mask_k_bias, use_qk_norm=use_qk_norm, device=device)
        if kv_mean_pool_kernel_k is not None or kv_mean_pool_kernel_v is not None:
            attn_kwargs.update(kv_mean_pool_kernel_k=kv_mean_pool_kernel_k,
                               kv_mean_pool_kernel_v=kv_mean_pool_kernel_v, kv_mean_pool_compress_norm=kv_mean_pool_compress_norm)
        self.attn = attn_class(dim, **attn_kwargs)
        self.ls1 = DinoV3LayerScale(dim, init_values=init_values,
                                    device=device) if init_values else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * ffn_ratio)
        self.mlp = ffn_layer(in_features=dim, hidden_features=mlp_hidden_dim,
                             act_layer=act_layer, drop=drop, bias=ffn_bias, device=device)
        self.ls2 = DinoV3LayerScale(dim, init_values=init_values,
                                    device=device) if init_values else nn.Identity()
        self.sample_drop_ratio = drop_path

    def _apply_ffn_residual(self, x: Tensor) -> Tensor:
        """Only write chunks back in place during inference: LayerNorm saves its input."""

        def _ffn_residual(t: Tensor) -> Tensor:
            return t + self.ls2(self.mlp(self.norm2(t)))

        if self.training or torch.is_grad_enabled():
            return _ffn_residual(x)

        row_chunk = self._FFN_ROW_CHUNK
        if x.dim() >= 2 and x.shape[0] >= row_chunk * 2:
            for s in range(0, x.shape[0], row_chunk):
                e = min(s + row_chunk, x.shape[0])
                x[s:e] = _ffn_residual(x[s:e])
            return x
        seq_chunk = self._FFN_SEQ_CHUNK
        if x.dim() >= 2 and x.shape[1] >= seq_chunk * 2:
            for s in range(0, x.shape[1], seq_chunk):
                e = min(s + seq_chunk, x.shape[1])
                x[:, s:e] = _ffn_residual(x[:, s:e])
            return x
        return _ffn_residual(x)

    def _forward_list(self, x_list: List[Tensor], rope_list: Optional[List[Optional[Tuple[Tensor, Tensor]]]] = None, kv_mean_pool_kwargs_list: Optional[List[Optional[dict]]] = None) -> List[Tensor]:
        x_out: List[Tensor] = []
        rope_iter = rope_list if rope_list is not None else [None] * len(x_list)
        kv_kwargs_iter = kv_mean_pool_kwargs_list if kv_mean_pool_kwargs_list is not None else [
            None] * len(x_list)
        for x, rope, kv_kwargs in zip(x_list, rope_iter, kv_kwargs_iter):
            x_attn = x + self.ls1(self.attn(self.norm1(x), rope=rope,
                                  kv_mean_pool_kwargs=kv_kwargs))
            x_out.append(self._apply_ffn_residual(x_attn))
        return x_out

    def forward_serial(self, tokens: Tensor, order: Tensor, inverse: Tensor, patch_size: int, patch_start: int, include_prefix_kv: bool = False, prefix_kv_indices: Optional[Sequence[int]] = None, shard=None) -> Tensor:
        """Serialized forward: pre-norm window attention and FFN on patch tokens only.

        ``tokens`` has shape ``[B, F, N, C]``; the special-token prefix is left unchanged.
        """
        assert tokens.dim() == 4, f'forward_serial expects [B, F, N, C], got shape {tokens.shape}'
        patch_start = int(patch_start)
        C = tokens.shape[3]
        prefix = tokens[:, :, :patch_start, :]
        patch = tokens[:, :, patch_start:, :]
        tokens_normed = self.norm1(tokens)
        attn_out = self.attn.compute_serial_attention(tokens_normed, order=order, inverse=inverse, patch_size=patch_size,
                                                      patch_start=patch_start, include_prefix_kv=include_prefix_kv,
                                                      prefix_kv_indices=prefix_kv_indices, shard=shard)
        if attn_out.dim() == 3:
            B, num_frames = (tokens.shape[0], tokens.shape[1])
            n_patch = tokens.shape[2] - patch_start
            attn_patch = attn_out.reshape(B, num_frames, n_patch, C)
            if shard is not None or self.training or torch.is_grad_enabled():
                patch = patch + self.ls1(attn_patch)
                patch = patch + self.ls2(self.mlp(self.norm2(patch)))
                return torch.cat([prefix, patch], dim=2)
            tokens[:, :, patch_start:, :] = tokens[:, :, patch_start:, :] + self.ls1(attn_patch)
            ffn_frame_chunk = max(1, 4096 // max(n_patch, 1))
            for f0 in range(0, num_frames, ffn_frame_chunk):
                f1 = min(f0 + ffn_frame_chunk, num_frames)
                sl = tokens[:, f0:f1, patch_start:, :]
                tokens[:, f0:f1, patch_start:, :] = sl + self.ls2(self.mlp(self.norm2(sl)))
            return tokens
        attn_patch = attn_out[:, :, patch_start:, :]
        patch = patch + self.ls1(attn_patch)
        patch = patch + self.ls2(self.mlp(self.norm2(patch)))
        return torch.cat([prefix, patch], dim=2)

    def forward_register_cross(self, tokens: Tensor, patch_start: int, shard=None) -> Tensor:
        """Update only the special-token prefix by attending to all tokens of all frames."""
        assert tokens.dim() == 4, f'forward_register_cross expects [B, F, N, C], got {tokens.shape}'
        patch_start = int(patch_start)
        prefix = tokens[:, :, :patch_start, :]
        tokens_normed = self.norm1(tokens)
        attn_out_full = self.attn.compute_register_cross_attention(
            tokens_normed, patch_start=patch_start, shard=shard)
        if shard is not None or self.training or torch.is_grad_enabled():
            new_prefix = prefix + self.ls1(attn_out_full)
            new_prefix = new_prefix + self.ls2(self.mlp(self.norm2(new_prefix)))
            return torch.cat([new_prefix, tokens[:, :, patch_start:, :]], dim=2)
        tokens[:, :, :patch_start, :] = prefix + self.ls1(attn_out_full)
        new_prefix = tokens[:, :, :patch_start, :]
        tokens[:, :, :patch_start, :] = new_prefix + self.ls2(self.mlp(self.norm2(new_prefix)))
        return tokens

    def forward(self, x_or_x_list, rope_or_rope_list=None, kv_mean_pool_kwargs=None, attention_fn=None):
        if attention_fn is not None:
            x = x_or_x_list
            out = self.attn(self.norm1(x), rope=rope_or_rope_list, attention_fn=attention_fn)
            return self._apply_ffn_residual(x + self.ls1(out))
        if isinstance(x_or_x_list, Tensor):
            return self._forward_list([x_or_x_list], rope_list=[rope_or_rope_list], kv_mean_pool_kwargs_list=[kv_mean_pool_kwargs] if kv_mean_pool_kwargs is not None else None)[0]
        elif isinstance(x_or_x_list, list):
            if rope_or_rope_list is None:
                rope_or_rope_list = [None for _ in x_or_x_list]
            kv_kwargs_list: Optional[List[Optional[dict]]]
            if kv_mean_pool_kwargs is None:
                kv_kwargs_list = None
            elif isinstance(kv_mean_pool_kwargs, list):
                assert len(kv_mean_pool_kwargs) == len(x_or_x_list)
                kv_kwargs_list = kv_mean_pool_kwargs
            else:
                kv_kwargs_list = [kv_mean_pool_kwargs for _ in x_or_x_list]
            return self._forward_list(x_or_x_list, rope_list=rope_or_rope_list, kv_mean_pool_kwargs_list=kv_kwargs_list)
        else:
            raise AssertionError(
                f'DinoV3SelfAttentionBlock expects a Tensor or a list of Tensors, got {type(x_or_x_list)}')
