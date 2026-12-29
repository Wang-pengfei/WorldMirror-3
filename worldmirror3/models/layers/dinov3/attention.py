"""Self-attention modules and helpers for the DINOv3-style transformer stack."""
import math
from typing import List, Optional, Sequence, Tuple, Union
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from .kv_mean_pool import DinoV3KVMeanPool
from .utils import cat_keep_shapes, uncat_with_shapes
from wm_common.acceleration.attention import dense


def _rope_rotate_half(x: Tensor) -> Tensor:
    """Rotate the last dimension of ``x`` by half its size."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def _rope_apply(x: Tensor, sin: Tensor, cos: Tensor) -> Tensor:
    """Apply a (sin, cos) rotary embedding to the last dim of ``x``."""
    return x * cos + _rope_rotate_half(x) * sin


class DinoV3LinearKMaskedBias(nn.Linear):
    """Fused QKV projection whose key bias is masked out by ``bias_mask``."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        o = self.out_features
        assert o % 3 == 0
        if self.bias is not None:
            self.register_buffer('bias_mask', torch.full_like(self.bias, fill_value=math.nan))

    def forward(self, input: Tensor) -> Tensor:
        masked_bias = self.bias * \
            self.bias_mask.to(self.bias.dtype) if self.bias is not None else None
        return F.linear(input, self.weight, masked_bias)


class DinoV3SelfAttention(nn.Module):
    """Scaled-dot-product self-attention with optional Q/K LayerNorm and RoPE."""

    _ATTN_BATCH_CHUNK: int = 64

    def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = False, proj_bias: bool = True, attn_drop: float = 0.0, proj_drop: float = 0.0, mask_k_bias: bool = False, use_qk_norm: bool = False, kv_mean_pool_kernel_k: Optional[Union[int, Tuple[int, int]]] = None, kv_mean_pool_kernel_v: Optional[Union[int, Tuple[int, int]]] = None, kv_mean_pool_compress_norm: bool = True, device=None) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** (-0.5)
        self.use_qk_norm = use_qk_norm
        if self.use_qk_norm:
            self.q_norm = nn.LayerNorm(self.head_dim, eps=1e-05)
            self.k_norm = nn.LayerNorm(self.head_dim, eps=1e-05)
        else:
            self.q_norm = None
            self.k_norm = None
        linear_class = DinoV3LinearKMaskedBias if mask_k_bias else nn.Linear
        self.qkv = linear_class(dim, dim * 3, bias=qkv_bias, device=device)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias, device=device)
        self.proj_drop = nn.Dropout(proj_drop)
        if kv_mean_pool_kernel_k is None and kv_mean_pool_kernel_v is None:
            self.kv_mean_pool: Optional[DinoV3KVMeanPool] = None
        else:
            kernel_k = kv_mean_pool_kernel_k if kv_mean_pool_kernel_k is not None else (1, 1)
            kernel_v = kv_mean_pool_kernel_v if kv_mean_pool_kernel_v is not None else (1, 1)
            pool = DinoV3KVMeanPool(num_heads=num_heads, head_dim=self.head_dim,
                                    kernel_k=kernel_k, kernel_v=kernel_v, compress_norm=kv_mean_pool_compress_norm)
            self.kv_mean_pool = pool if pool.enabled else None

    def apply_rope(self, q: Tensor, k: Tensor, rope: Tuple[Tensor, Tensor]) -> Tuple[Tensor, Tensor]:
        q_dtype = q.dtype
        k_dtype = k.dtype
        sin, cos = rope
        rope_dtype = sin.dtype
        q = q.to(dtype=rope_dtype)
        k = k.to(dtype=rope_dtype)
        N = q.shape[-2]
        prefix = N - sin.shape[-2]
        assert prefix >= 0
        q_prefix = q[:, :, :prefix, :]
        q = _rope_apply(q[:, :, prefix:, :], sin, cos)
        q = torch.cat((q_prefix, q), dim=-2)
        k_prefix = k[:, :, :prefix, :]
        k = _rope_apply(k[:, :, prefix:, :], sin, cos)
        k = torch.cat((k_prefix, k), dim=-2)
        q = q.to(dtype=q_dtype)
        k = k.to(dtype=k_dtype)
        return (q, k)

    def forward(self, x: Tensor, attn_bias=None, rope: Optional[Tuple[Tensor, Tensor]] = None, kv_mean_pool_kwargs: Optional[dict] = None, attention_fn=None) -> Tensor:
        if not self.training and not torch.is_grad_enabled() and x.dim() == 3 and x.shape[0] >= self._ATTN_BATCH_CHUNK * 2:
            total = x.shape[0]
            chunk = int(self._ATTN_BATCH_CHUNK)
            out: Optional[Tensor] = None
            for start in range(0, total, chunk):
                end = min(start + chunk, total)
                rope_chunk = rope
                if rope is not None:
                    sin, cos = rope
                    if sin.ndim == 4:
                        rope_chunk = (sin[start:end], cos[start:end])
                qkv_chunk = self.qkv(x[start:end])
                attn_chunk = self.compute_attention(
                    qkv=qkv_chunk, attn_bias=attn_bias, rope=rope_chunk,
                    kv_mean_pool_kwargs=kv_mean_pool_kwargs, attention_fn=attention_fn)
                del qkv_chunk
                out_chunk = self.proj_drop(self.proj(attn_chunk))
                del attn_chunk
                if out is None:
                    out = torch.empty(
                        total, out_chunk.shape[1], out_chunk.shape[2], device=out_chunk.device, dtype=out_chunk.dtype)
                out[start:end] = out_chunk
                del out_chunk
            assert out is not None
            return out
        qkv = self.qkv(x)
        attn_v = self.compute_attention(qkv=qkv, attn_bias=attn_bias, rope=rope,
                                        kv_mean_pool_kwargs=kv_mean_pool_kwargs, attention_fn=attention_fn)
        x = self.proj(attn_v)
        x = self.proj_drop(x)
        return x

    def forward_list(self, x_list: List[Tensor], attn_bias=None, rope_list: Optional[List[Optional[Tuple[Tensor, Tensor]]]] = None, kv_mean_pool_kwargs_list: Optional[List[Optional[dict]]] = None) -> List[Tensor]:
        assert rope_list is not None and len(x_list) == len(rope_list)
        if kv_mean_pool_kwargs_list is None:
            kv_mean_pool_kwargs_list = [None] * len(x_list)
        assert len(kv_mean_pool_kwargs_list) == len(x_list)
        x_flat, shapes, num_tokens = cat_keep_shapes(x_list)
        qkv_flat = self.qkv(x_flat)
        qkv_list = uncat_with_shapes(qkv_flat, shapes, num_tokens)
        attn_out: List[Tensor] = []
        for qkv, _, rope, kv_kwargs in zip(qkv_list, shapes, rope_list, kv_mean_pool_kwargs_list):
            attn_out.append(self.compute_attention(qkv, attn_bias=attn_bias,
                                                   rope=rope, kv_mean_pool_kwargs=kv_kwargs))
        x_flat, shapes, num_tokens = cat_keep_shapes(attn_out)
        x_flat = self.proj(x_flat)
        return uncat_with_shapes(x_flat, shapes, num_tokens)

    def _qkv_split_weight_bias(self) -> Tuple[Tensor, Optional[Tensor], int]:
        """Return the fused QKV weight, its (key-masked) bias and the per-projection width."""
        dim = self.num_heads * self.head_dim
        weight = self.qkv.weight
        bias = self.qkv.bias
        if bias is not None and getattr(self.qkv, 'bias_mask', None) is not None:
            bias = bias * self.qkv.bias_mask.to(dtype=bias.dtype)
        return (weight, bias, dim)

    def _flash_dtype(self, ref: Tensor) -> torch.dtype:
        """Choose the attention input dtype for dense, window and register paths."""
        # CPU SDPA supports full precision. Downcasting here rounds each CP
        # shard's KV gradients before reduce-scatter, even in FP32 training.
        if self.training and ref.device.type == "cpu":
            return ref.dtype
        if ref.dtype in (torch.float16, torch.bfloat16):
            return ref.dtype
        cast_dtype = torch.get_autocast_dtype(
            'cuda') if torch.is_autocast_enabled() else torch.bfloat16
        if cast_dtype not in (torch.float16, torch.bfloat16):
            cast_dtype = torch.bfloat16
        return cast_dtype

    def _project_qkv(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        q, k, v = self.qkv(x).reshape(*x.shape[:2], 3, self.num_heads, self.head_dim).unbind(2)
        if self.use_qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        return q, k, v

    def _batched_windows(self, patch: Tensor, prefix: Optional[Tensor], order: Optional[Tensor],
                         inverse: Optional[Tensor], window: int) -> Tensor:
        """Project once and batch the windows, including the shared prefix KV, for backward."""
        b, length, channels = patch.shape
        heads, dim = self.num_heads, self.head_dim
        n_windows = (length + window - 1) // window
        pad = n_windows * window - length
        index = order.view(b, length, 1, 1).expand(-1, -1, heads, dim) if order is not None else None

        def windows(t):
            if index is not None:
                t = t.gather(1, index)
            if pad:
                t = torch.cat((t, t[:, -pad:]), dim=1)
            return t.reshape(b * n_windows, window, heads, dim)

        q, k, v = map(windows, self._project_qkv(patch))
        if prefix is not None:
            _, pk, pv = self._project_qkv(prefix)

            def repeat_prefix(t):
                return t[:, None].expand(-1, n_windows, -1, -1, -1).reshape(
                    b * n_windows, -1, heads, dim
                )

            k = torch.cat((k, repeat_prefix(pk)), dim=1)
            v = torch.cat((v, repeat_prefix(pv)), dim=1)

        dtype = self._flash_dtype(q)
        out = dense(q.to(dtype), k.to(dtype), v.to(dtype), network="worldmirror3").to(q.dtype)
        out = out.reshape(b, n_windows * window, channels)[:, :length]
        if inverse is not None:
            out = out.gather(1, inverse[..., None].expand(-1, -1, channels))
        return self.proj(out)

    def compute_serial_attention(self, x: Tensor, order: Tensor, inverse: Tensor, patch_size: int, patch_start: int, include_prefix_kv: bool = False, prefix_kv_indices: Optional[Sequence[int]] = None, shard=None) -> Tensor:
        """Windowed attention over patch tokens serialized along a space-filling curve.

        Patch tokens of all frames are gathered in ``order`` and split into windows
        of ``patch_size`` tokens. Each window attends to itself and, optionally, to
        the special-token prefix. Returns projected patch outputs of shape
        ``[B, num_frames * num_patches, C]`` in the original token order.
        """
        assert x.dim() == 4, f'compute_serial_attention expects [B, F, N, C], got {x.shape}'
        B, num_frames, N, C = x.shape
        num_heads, head_dim = (self.num_heads, self.head_dim)
        prefix = x[:, :, :patch_start, :]
        patch = x[:, :, patch_start:, :]
        n_patch = patch.shape[2]
        M = num_frames * n_patch
        patch_flat = patch.reshape(B, M, C)
        window = int(patch_size)
        if window <= 0 or window >= M:
            window = M
        num_windows = (M + window - 1) // window
        pad = num_windows * window - M
        prefix_flat = None
        if include_prefix_kv:
            if prefix_kv_indices is None:
                prefix_kv = prefix
                slots_per_frame = patch_start
            else:
                idx_list = list(prefix_kv_indices)
                assert len(idx_list) > 0, 'prefix_kv_indices must be non-empty'
                for i in idx_list:
                    assert 0 <= int(
                        i) < patch_start, f'prefix_kv_indices entry {i} out of range [0, {patch_start})'
                idx_tensor = torch.as_tensor(idx_list, dtype=torch.long, device=prefix.device)
                prefix_kv = prefix.index_select(2, idx_tensor)
                slots_per_frame = int(idx_tensor.shape[0])
            prefix_flat = prefix_kv.reshape(B, num_frames * slots_per_frame, C)
        if shard is not None:
            return shard.windows(patch, prefix_kv if include_prefix_kv else None,
                                 order, inverse, int(patch_size), self._batched_windows)
        if self.training or torch.is_grad_enabled():
            return self._batched_windows(patch_flat, prefix_flat, order, inverse, window)

        # Stream windows at inference to avoid materializing a full sequence of QKV.
        weight, bias, dim = self._qkv_split_weight_bias()
        bq = bias[:dim] if bias is not None else None
        bk = bias[dim:2 * dim] if bias is not None else None
        bv = bias[2 * dim:] if bias is not None else None
        w_proj = self.proj.weight
        b_proj = self.proj.bias
        k_prefix = v_prefix = None
        if prefix_flat is not None:
            num_prefix = prefix_flat.shape[1]
            k_prefix = F.linear(prefix_flat, weight[dim:2 * dim], bk).reshape(B, num_prefix, num_heads, head_dim)
            v_prefix = F.linear(prefix_flat, weight[2 * dim:], bv).reshape(B, num_prefix, num_heads, head_dim)
            if self.use_qk_norm:
                k_prefix = self.k_norm(k_prefix)
            del prefix_flat
        flash_dtype = self._flash_dtype(patch_flat)
        if k_prefix is not None and k_prefix.dtype != flash_dtype:
            k_prefix = k_prefix.to(flash_dtype)
            v_prefix = v_prefix.to(flash_dtype)
        if torch.is_autocast_enabled() or patch_flat.dtype in (torch.float16, torch.bfloat16):
            out_dtype = flash_dtype
        else:
            out_dtype = patch_flat.dtype
        out = torch.empty(B, M, C, device=patch_flat.device, dtype=out_dtype)
        for win in range(num_windows):
            start = win * window
            end = min(start + window, M)
            n_valid = end - start
            window_idx = order[:, start:end]
            if pad > 0 and win == num_windows - 1:
                attn_idx = torch.cat([window_idx, order[:, M - pad:M]], dim=1)
            else:
                attn_idx = window_idx
            n_attn = attn_idx.shape[1]
            window_tokens = torch.gather(patch_flat, 1, attn_idx.unsqueeze(-1).expand(B, n_attn, C))
            q = F.linear(window_tokens, weight[:dim], bq).reshape(B, n_attn, num_heads, head_dim)
            k = F.linear(window_tokens, weight[dim:2 * dim], bk).reshape(B, n_attn, num_heads, head_dim)
            v = F.linear(window_tokens, weight[2 * dim:], bv).reshape(B, n_attn, num_heads, head_dim)
            del window_tokens
            if self.use_qk_norm:
                q = self.q_norm(q)
                k = self.k_norm(k)
            if q.dtype != flash_dtype:
                q = q.to(flash_dtype)
                k = k.to(flash_dtype)
                v = v.to(flash_dtype)
            if k_prefix is not None:
                k_all = torch.cat([k, k_prefix], dim=1)
                v_all = torch.cat([v, v_prefix], dim=1)
                attn_out = dense(q.contiguous(), k_all.contiguous(), v_all.contiguous(), network="worldmirror3")
                del k_all, v_all
            else:
                attn_out = dense(q.contiguous(), k.contiguous(), v.contiguous(), network="worldmirror3")
            del q, k, v
            y = attn_out.reshape(B, n_attn, C)[:, :n_valid]
            del attn_out
            if y.dtype != w_proj.dtype and (not torch.is_autocast_enabled()):
                y = y.to(w_proj.dtype)
            y = F.linear(y, w_proj, b_proj)
            out.scatter_(1, window_idx.unsqueeze(-1).expand(B, n_valid, C), y.to(out.dtype))
            del y, window_idx, attn_idx
        return out

    def compute_register_cross_attention(self, x: Tensor, patch_start: int, shard=None) -> Tensor:
        """Let the special-token prefix of every frame attend to all tokens of all frames.

        Returns the projected prefix outputs of shape ``[B, F, patch_start, C]``.
        """
        assert x.dim() == 4, f'compute_register_cross_attention expects [B, F, N, C], got {x.shape}'
        B, num_frames, N, C = x.shape
        num_heads, head_dim = (self.num_heads, self.head_dim)
        patch_start = int(patch_start)
        num_prefix = num_frames * patch_start
        num_tokens = num_frames * N
        if shard is not None or self.training or torch.is_grad_enabled():
            q, k, v = self._project_qkv(x.reshape(B, num_tokens, C))
            q = q.reshape(B, num_frames, N, num_heads, head_dim)[:, :, :patch_start]
            q = q.reshape(B, num_prefix, num_heads, head_dim)
            dtype = self._flash_dtype(q)
            if shard is not None:
                out = shard.attention(q.to(dtype), k.to(dtype), v.to(dtype), tokens_per_frame=N).to(q.dtype)
            else:
                out = dense(q.to(dtype), k.to(dtype), v.to(dtype), network="worldmirror3").to(q.dtype)
            return self.proj(out.reshape(B, num_prefix, C)).reshape(B, num_frames, patch_start, C)

        weight, bias, dim = self._qkv_split_weight_bias()
        bq = bias[:dim] if bias is not None else None
        bk = bias[dim:2 * dim] if bias is not None else None
        bv = bias[2 * dim:] if bias is not None else None
        prefix_flat = x[:, :, :patch_start, :].reshape(B, num_prefix, C)
        x_flat = x.reshape(B, num_tokens, C)
        q = F.linear(prefix_flat, weight[:dim], bq).reshape(B, num_prefix, num_heads, head_dim)
        k = F.linear(x_flat, weight[dim:2 * dim], bk).reshape(B, num_tokens, num_heads, head_dim)
        v = F.linear(x_flat, weight[2 * dim:], bv).reshape(B, num_tokens, num_heads, head_dim)
        del prefix_flat, x_flat
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        flash_dtype = self._flash_dtype(q)
        if q.dtype != flash_dtype:
            q = q.to(flash_dtype)
            k = k.to(flash_dtype)
            v = v.to(flash_dtype)
        out_prefix = dense(q.contiguous(), k.contiguous(), v.contiguous(), network="worldmirror3")
        del q, k, v
        out_prefix = out_prefix.reshape(B, num_prefix, C)
        w_proj = self.proj.weight
        if out_prefix.dtype != w_proj.dtype and (not torch.is_autocast_enabled()):
            out_prefix = out_prefix.to(w_proj.dtype)
        out_prefix = F.linear(out_prefix, w_proj, self.proj.bias)
        return out_prefix.reshape(B, num_frames, patch_start, C)

    def compute_attention(self, qkv: Tensor, attn_bias=None, rope: Optional[Tuple[Tensor, Tensor]] = None, kv_mean_pool_kwargs: Optional[dict] = None, attention_fn=None) -> Tensor:
        assert attn_bias is None
        B, N, _ = qkv.shape
        C = self.qkv.in_features
        qkv = qkv.reshape(B, N, 3, self.num_heads, C // self.num_heads)
        q, k, v = torch.unbind(qkv, 2)
        q, k, v = [t.transpose(1, 2) for t in [q, k, v]]
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        if rope is not None:
            q, k = self.apply_rope(q, k, rope)
        if self.kv_mean_pool is not None and kv_mean_pool_kwargs is not None:
            k, v = self.kv_mean_pool(k, v, **kv_mean_pool_kwargs)
        in_dtype = q.dtype
        cast_dtype = self._flash_dtype(q)
        q, k, v = (q.to(cast_dtype), k.to(cast_dtype), v.to(cast_dtype))
        q_ = q.transpose(1, 2).contiguous()
        k_ = k.transpose(1, 2).contiguous()
        v_ = v.transpose(1, 2).contiguous()
        if attention_fn is None:
            x = dense(q_, k_, v_, network="worldmirror3")
        else:
            x = attention_fn(q_, k_, v_)
        return x.to(in_dtype).reshape(B, N, C)
