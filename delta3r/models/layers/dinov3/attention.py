import os
from typing import Any, Dict, List, Optional, Tuple, Union
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from .utils import cat_keep_shapes, uncat_with_shapes
from wm_common.acceleration.attention import dense
from wm_common.acceleration import current
from .attention_magi import (
    _build_chunk_causal_ranges,
    magi_chunkwise_causal_attention,
)


def _run_dense_attention_core(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    input_dtype = q.dtype
    use_deterministic_fa = (
        q.is_cuda
        and int(os.environ.get("DETERMINISTIC", "0")) != 0
        and torch.are_deterministic_algorithms_enabled()
    )
    if input_dtype in (torch.float16, torch.bfloat16) or use_deterministic_fa:
        if input_dtype in (torch.float16, torch.bfloat16):
            compute_dtype = input_dtype
        else:
            compute_dtype = torch.bfloat16
            q = q.to(compute_dtype)
            k = k.to(compute_dtype)
            v = v.to(compute_dtype)
        out = dense(
            q.transpose(1, 2).contiguous(),
            k.transpose(1, 2).contiguous(),
            v.transpose(1, 2).contiguous(),
            network="delta3r",
        ).transpose(1, 2)
        return out.to(input_dtype) if out.dtype != input_dtype else out
    return F.scaled_dot_product_attention(q, k, v)


def _magi_chunk_causal_core(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    chunk_seq_length: int,
    k_chunk_seq_length: Optional[int],
    window_size: int,
    sink_first_chunk: bool,
    sink_first_n_chunks: int,
    block_sink_tokens: int,
    softmax_scale: Optional[float] = None,
    auto_range_merge: bool = False,
    query_frame_offset: Optional[int] = None,
) -> Tensor:
    Nq = int(q.shape[-2])
    Nk = int(k.shape[-2])
    Cq = int(chunk_seq_length)
    if Cq <= 0 or Nq == 0 or Nq % Cq != 0:
        raise ValueError(
            f"chunk-causal core: Nq={Nq} is not divisible by chunk_seq_length={Cq}."
        )
    num_frames = Nq // Cq
    partial = query_frame_offset is not None
    query_frame_offset = query_frame_offset or 0
    if query_frame_offset < 0:
        raise ValueError("Invalid query frame offset")
    if k_chunk_seq_length is None:
        if Nk == 0 or Nk % num_frames != 0:
            raise ValueError(
                f"chunk-causal core: cannot auto-derive k_chunk_seq_length from Nk={Nk}, num_frames={num_frames}."
            )
        Ck = Nk // num_frames
    else:
        Ck = int(k_chunk_seq_length)
        if (Ck <= 0 or Nk % Ck or query_frame_offset + num_frames > Nk // Ck
                or (not partial and Nk != num_frames * Ck)):
            raise ValueError(
                f"chunk-causal core: Nk={Nk} does not match num_frames({num_frames}) * k_chunk_seq_length({Ck})."
            )
    in_dtype = q.dtype
    if q.is_cuda and in_dtype not in (torch.float16, torch.bfloat16):
        cast_dtype = (
            torch.get_autocast_dtype("cuda")
            if torch.is_autocast_enabled()
            else torch.bfloat16
        )
        if cast_dtype not in (torch.float16, torch.bfloat16):
            cast_dtype = torch.bfloat16
        q = q.to(cast_dtype)
        k = k.to(cast_dtype)
        v = v.to(cast_dtype)
    if current(q.device, "delta3r").backend != "native":
        # Normalize over the union of visible keys in one softmax per frame.
        # This avoids allocating a quadratic mask for a long video.
        queries, keys, _ = _build_chunk_causal_ranges(
            Nk // Ck, Cq, Ck, window_size, sink_first_chunk, block_sink_tokens,
            sink_first_n_chunks,
        )
        by_frame = {}
        for span, key in zip(queries, keys):
            lo, hi = (i - query_frame_offset * Cq for i in span)
            if 0 <= lo < Nq:
                by_frame.setdefault((lo, hi), []).append(key)
        outputs = []
        for (lo, hi), ranges in by_frame.items():
            def gather(x):
                parts = [x[:, :, a:b] for a, b in ranges]
                return (parts[0] if len(parts) == 1 else torch.cat(parts, dim=2)).transpose(1, 2)

            outputs.append(dense(
                q[:, :, lo:hi].transpose(1, 2), gather(k), gather(v),
                softmax_scale=softmax_scale, network="delta3r",
            ))
        return torch.cat(outputs, dim=1).transpose(1, 2).to(in_dtype)
    out = magi_chunkwise_causal_attention(
        q,
        k,
        v,
        chunk_seq_length=Cq,
        k_chunk_seq_length=Ck,
        window_size=int(window_size),
        sink_first_chunk=bool(sink_first_chunk),
        sink_first_n_chunks=int(sink_first_n_chunks),
        block_sink_tokens=int(block_sink_tokens),
        softmax_scale=softmax_scale,
        auto_range_merge=bool(auto_range_merge),
        query_frame_offset=query_frame_offset if partial else None,
    )
    if out.dtype != in_dtype:
        out = out.to(in_dtype)
    return out


def _append_window_frame(cache, k, v, window, tokens):
    """Append in place. Returned views are valid until the next streaming step."""
    # Store tokens before heads so FlashAttention can consume a linear window
    # directly. Anchors stay fixed, only the following 'window' frames rotate.
    count = cache["num_frames"]
    if cache["kind"] == "bidir_sink_prefill":
        anchors = count
        capacity = min(8, window)
        old = (cache["first_k"], cache["first_v"])
    else:
        anchors = cache["anchors"]
        capacity = cache["capacity"]
        old = (cache["keys"], cache["values"])
    recent = count - anchors
    grow = recent == capacity and capacity < window
    if grow:
        capacity = min(window, capacity * 2)
    slot = recent % window
    start = (anchors + slot) * tokens
    end = start + tokens

    def append(previous, current):
        if recent == 0 or grow:
            # A session may alternate between inference_mode and no_grad.
            with torch.inference_mode(False):
                buf = current.new_empty(
                    current.size(0),
                    (anchors + capacity) * tokens,
                    current.size(1),
                    current.size(3),
                )
            buf[:, :start].copy_(previous.transpose(1, 2) if recent == 0 else previous)
        else:
            buf = previous
        buf[:, start:end].copy_(current.transpose(1, 2))
        if recent < window or end == buf.size(1):
            visible = buf[:, :end]
        else:
            # Preserve key order and BF16 reductions across the wrap point.
            split = anchors * tokens
            visible = torch.cat(
                (buf[:, :split], buf[:, end:], buf[:, split:end]), dim=1
            )
        return buf, visible.transpose(1, 2)

    keys, visible_k = append(old[0], k)
    values, visible_v = append(old[1], v)
    return (
        visible_k,
        visible_v,
        {
            "kind": "window_ring",
            "num_frames": count + 1,
            "anchors": anchors,
            "capacity": capacity,
            "window": window,
            "tokens_per_frame": tokens,
            "keys": keys,
            "values": values,
        },
    )


def _streaming_window_cache_update(
    kv_cache: Optional[Union[Tuple[Tensor, Tensor], Dict[str, Any]]],
    current_k: Tensor,
    current_v: Tensor,
    *,
    tokens_per_frame: int,
    window_size: int,
    sink_first_chunk: bool,
    block_sink_tokens: int,
    sink_first_n_chunks: int = 1,
    detach_cache: bool = True,
) -> Tuple[Tensor, Tensor, Union[Tuple[Tensor, Tensor], Dict[str, Any]]]:
    W = int(window_size)
    N = int(tokens_per_frame)
    bst = min(max(0, int(block_sink_tokens)), N)
    sink_frames = max(0, int(sink_first_n_chunks)) if sink_first_chunk else 0
    if isinstance(kv_cache, dict) and kv_cache.get("kind") in (
        "bidir_sink_prefill",
        "window_ring",
    ):
        ring = kv_cache["kind"] == "window_ring"
        if (
            W > 0
            and bst == 0
            and detach_cache
            and not torch.is_grad_enabled()
            and kv_cache["tokens_per_frame"] == N
            and kv_cache.get("window", W) == W
            and kv_cache.get("anchors", kv_cache["num_frames"]) == sink_frames
        ):
            return _append_window_frame(kv_cache, current_k, current_v, W, N)
        if ring:
            raise ValueError("Streaming cache configuration changed. Reset the stream.")
    has_bidir_prefill = isinstance(kv_cache, dict) and (
        kv_cache.get("kind") == "bidir_sink_prefill"
        or bool(kv_cache.get("bidir_sink_prefilled", False))
    )
    if sink_frames > 1 and (not has_bidir_prefill):
        raise NotImplementedError(
            f"streaming/KV-cache attention cannot represent a bidirectional {sink_frames}-frame sink prefix without prefill"
        )
    if W <= 0:
        if has_bidir_prefill:
            first_k, first_v = (kv_cache["first_k"], kv_cache["first_v"])
            recent_k, recent_v = (kv_cache.get("recent_k"), kv_cache.get("recent_v"))
            k_all = torch.cat(
                [x for x in (first_k, recent_k, current_k) if x is not None], dim=2
            )
            v_all = torch.cat(
                [x for x in (first_v, recent_v, current_v) if x is not None], dim=2
            )
            cur_k = current_k.detach() if detach_cache else current_k
            cur_v = current_v.detach() if detach_cache else current_v
            recent_k = (
                cur_k if recent_k is None else torch.cat([recent_k, cur_k], dim=2)
            )
            recent_v = (
                cur_v if recent_v is None else torch.cat([recent_v, cur_v], dim=2)
            )
            return (
                k_all,
                v_all,
                {
                    "kind": "bidir_sink_prefill",
                    "first_k": first_k,
                    "first_v": first_v,
                    "block_k": None,
                    "block_v": None,
                    "recent_k": recent_k,
                    "recent_v": recent_v,
                    "num_frames": int(kv_cache.get("num_frames", sink_frames)) + 1,
                    "tokens_per_frame": N,
                },
            )
        if kv_cache is None:
            k_all, v_all = (current_k, current_v)
        elif isinstance(kv_cache, dict):
            parts_k = [
                kv_cache.get("first_k"),
                kv_cache.get("block_k"),
                kv_cache.get("recent_k"),
                current_k,
            ]
            parts_v = [
                kv_cache.get("first_v"),
                kv_cache.get("block_v"),
                kv_cache.get("recent_v"),
                current_v,
            ]
            k_all = torch.cat([x for x in parts_k if x is not None], dim=2)
            v_all = torch.cat([x for x in parts_v if x is not None], dim=2)
        else:
            k_all = torch.cat([kv_cache[0].to(current_k.dtype), current_k], dim=2)
            v_all = torch.cat([kv_cache[1].to(current_v.dtype), current_v], dim=2)
        next_k = k_all.detach() if detach_cache else k_all
        next_v = v_all.detach() if detach_cache else v_all
        return (k_all, v_all, (next_k, next_v))
    if isinstance(kv_cache, dict):
        first_k, first_v = (kv_cache.get("first_k"), kv_cache.get("first_v"))
        block_k, block_v = (kv_cache.get("block_k"), kv_cache.get("block_v"))
        recent_k, recent_v = (kv_cache.get("recent_k"), kv_cache.get("recent_v"))
        num_frames = int(kv_cache.get("num_frames", 0))
    elif kv_cache is not None:
        first_k = first_v = block_k = block_v = None
        recent_k, recent_v = kv_cache
        num_frames = recent_k.shape[2] // N
    else:
        first_k = first_v = block_k = block_v = recent_k = recent_v = None
        num_frames = 0
    visible_k = [x for x in (first_k, block_k, recent_k, current_k) if x is not None]
    visible_v = [x for x in (first_v, block_v, recent_v, current_v) if x is not None]
    k_all = torch.cat(visible_k, dim=2)
    v_all = torch.cat(visible_v, dim=2)
    cur_k = current_k.detach() if detach_cache else current_k
    cur_v = current_v.detach() if detach_cache else current_v
    if num_frames < sink_frames:
        first_k = cur_k if first_k is None else torch.cat([first_k, cur_k], dim=2)
        first_v = cur_v if first_v is None else torch.cat([first_v, cur_v], dim=2)
    else:
        recent_k = cur_k if recent_k is None else torch.cat([recent_k, cur_k], dim=2)
        recent_v = cur_v if recent_v is None else torch.cat([recent_v, cur_v], dim=2)
    max_recent_frames = max(0, W - 1)
    recent_frames = 0 if recent_k is None else recent_k.shape[2] // N
    evict_frames = max(0, recent_frames - max_recent_frames)
    if evict_frames > 0:
        evict_tokens = evict_frames * N
        evicted_k = recent_k[:, :, :evict_tokens]
        evicted_v = recent_v[:, :, :evict_tokens]
        recent_k = recent_k[:, :, evict_tokens:]
        recent_v = recent_v[:, :, evict_tokens:]
        if recent_k.shape[2] == 0:
            recent_k = recent_v = None
        if bst > 0:
            B, H, _, D = evicted_k.shape
            stripe_k = evicted_k.reshape(B, H, evict_frames, N, D)[
                :, :, :, :bst
            ].reshape(B, H, -1, D)
            stripe_v = evicted_v.reshape(B, H, evict_frames, N, D)[
                :, :, :, :bst
            ].reshape(B, H, -1, D)
            block_k = (
                stripe_k if block_k is None else torch.cat([block_k, stripe_k], dim=2)
            )
            block_v = (
                stripe_v if block_v is None else torch.cat([block_v, stripe_v], dim=2)
            )
    next_cache: Dict[str, Any] = {
        "kind": "windowed",
        "bidir_sink_prefilled": bool(has_bidir_prefill),
        "first_k": first_k,
        "first_v": first_v,
        "block_k": block_k,
        "block_v": block_v,
        "recent_k": recent_k,
        "recent_v": recent_v,
        "num_frames": num_frames + 1,
        "tokens_per_frame": N,
    }
    return (k_all, v_all, next_cache)


def make_bidir_sink_prefill_cache(
    k: Tensor,
    v: Tensor,
    *,
    sink_frames: int,
    tokens_per_frame: int,
    detach: bool = True,
) -> Dict[str, Any]:
    expected = int(sink_frames) * int(tokens_per_frame)
    if k.shape[2] != expected or v.shape[2] != expected:
        raise ValueError(
            f"bidir sink prefill cache token mismatch: k={k.shape[2]}, v={v.shape[2]}, expected={expected}"
        )
    if detach:
        k, v = (k.detach(), v.detach())
    return {
        "kind": "bidir_sink_prefill",
        "first_k": k,
        "first_v": v,
        "block_k": None,
        "block_v": None,
        "recent_k": None,
        "recent_v": None,
        "num_frames": int(sink_frames),
        "tokens_per_frame": int(tokens_per_frame),
    }


def _rope_rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def _rope_apply(x: Tensor, sin: Tensor, cos: Tensor) -> Tensor:
    return x * cos + _rope_rotate_half(x) * sin


class DinoV3LinearKMaskedBias(nn.Linear):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        o = self.out_features
        assert o % 3 == 0
        if self.bias is not None:
            # Frame blocks can be built without an encoder initializer or checkpoint.
            mask = torch.ones_like(self.bias)
            mask[o // 3 : 2 * o // 3].zero_()
            self.register_buffer("bias_mask", mask)

    def forward(self, input: Tensor) -> Tensor:
        masked_bias = (
            self.bias * self.bias_mask.to(self.bias.dtype)
            if self.bias is not None
            else None
        )
        return F.linear(input, self.weight, masked_bias)


class DinoV3SelfAttention(nn.Module):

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
    ) -> None:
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

    def apply_rope(
        self, q: Tensor, k: Tensor, rope: Tuple[Tensor, Tensor]
    ) -> Tuple[Tensor, Tensor]:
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

    def project_kv_for_cache(
        self,
        x: Tensor,
        rope: Optional[Tuple[Tensor, Tensor]] = None,
        *,
        detach: bool = True,
    ) -> Tuple[Tensor, Tensor]:
        B, N, _ = x.shape
        C = self.qkv.in_features
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        _q, k, v = torch.unbind(qkv, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if self.use_qk_norm:
            k = self.k_norm(k)
        if rope is not None:
            q_dummy = torch.zeros_like(k)
            _q_dummy, k = self.apply_rope(q_dummy, k, rope)
        if detach:
            k, v = (k.detach(), v.detach())
        return (k, v)

    def forward(
        self,
        x: Tensor,
        attn_bias=None,
        rope: Optional[Tuple[Tensor, Tensor]] = None,
        causal_kwargs: Optional[dict] = None,
        kv_cache: Optional[Union[Tuple[Tensor, Tensor], Dict[str, Any]]] = None,
        out_kv: Optional[dict] = None,
    ) -> Tensor:
        if kv_cache is not None or out_kv is not None:
            return self._forward_streaming_kv(x, rope, kv_cache, out_kv, causal_kwargs)
        qkv = self.qkv(x)
        attn_v = self.compute_attention(
            qkv=qkv, attn_bias=attn_bias, rope=rope, causal_kwargs=causal_kwargs
        )
        x = self.proj(attn_v)
        x = self.proj_drop(x)
        return x

    def _forward_streaming_kv(
        self,
        x: Tensor,
        rope: Optional[Tuple[Tensor, Tensor]],
        kv_cache: Optional[Union[Tuple[Tensor, Tensor], Dict[str, Any]]],
        out_kv: Optional[dict],
        causal_kwargs: Optional[dict] = None,
    ) -> Tensor:
        B, N, _ = x.shape
        C = self.qkv.in_features
        qkv = self.qkv(x)
        qkv = qkv.reshape(B, N, 3, self.num_heads, C // self.num_heads)
        q, k, v = torch.unbind(qkv, 2)
        q, k, v = [t.transpose(1, 2) for t in (q, k, v)]
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        if rope is not None:
            q, k = self.apply_rope(q, k, rope)
        _ck = causal_kwargs or {}
        k, v, next_cache = _streaming_window_cache_update(
            kv_cache,
            k,
            v,
            tokens_per_frame=N,
            window_size=int(_ck.get("window_size", 0) or 0),
            sink_first_chunk=bool(_ck.get("sink_first_chunk", True)),
            block_sink_tokens=int(_ck.get("block_sink_tokens", 0) or 0),
            sink_first_n_chunks=int(_ck.get("sink_first_n_chunks", 1) or 0),
            detach_cache=bool(_ck.get("detach_cache", True)),
        )
        if out_kv is not None:
            out_kv["cache"] = next_cache
            _detach = bool(_ck.get("detach_cache", True))
            out_kv["k"] = k.detach() if _detach else k
            out_kv["v"] = v.detach() if _detach else v
        attn_v = _run_dense_attention_core(q, k, v)
        attn_v = attn_v.transpose(1, 2).reshape(B, N, C)
        attn_v = self.proj(attn_v)
        attn_v = self.proj_drop(attn_v)
        return attn_v

    def forward_list(
        self,
        x_list: List[Tensor],
        attn_bias=None,
        rope_list: Optional[List[Optional[Tuple[Tensor, Tensor]]]] = None,
        causal_kwargs_list: Optional[List[Optional[dict]]] = None,
    ) -> List[Tensor]:
        assert rope_list is not None and len(x_list) == len(rope_list)
        if causal_kwargs_list is None:
            causal_kwargs_list = [None] * len(x_list)
        assert len(causal_kwargs_list) == len(x_list)
        x_flat, shapes, num_tokens = cat_keep_shapes(x_list)
        qkv_flat = self.qkv(x_flat)
        qkv_list = uncat_with_shapes(qkv_flat, shapes, num_tokens)
        att_out: List[Tensor] = []
        for qkv, _, rope, causal_kw in zip(
            qkv_list, shapes, rope_list, causal_kwargs_list
        ):
            att_out.append(
                self.compute_attention(
                    qkv, attn_bias=attn_bias, rope=rope, causal_kwargs=causal_kw
                )
            )
        x_flat, shapes, num_tokens = cat_keep_shapes(att_out)
        x_flat = self.proj(x_flat)
        return uncat_with_shapes(x_flat, shapes, num_tokens)

    def compute_attention(
        self,
        qkv: Tensor,
        attn_bias=None,
        rope: Optional[Tuple[Tensor, Tensor]] = None,
        causal_kwargs: Optional[dict] = None,
    ) -> Tensor:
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
        x = self._run_attention_core(q, k, v, causal_kwargs=causal_kwargs)
        x = x.transpose(1, 2)
        return x.reshape([B, N, C])

    def _run_attention_core(
        self, q: Tensor, k: Tensor, v: Tensor, *, causal_kwargs: Optional[dict] = None
    ) -> Tensor:
        del causal_kwargs
        return _run_dense_attention_core(q, k, v)


class MagiCausalDinoV3SelfAttention(DinoV3SelfAttention):

    def __init__(
        self,
        *args,
        chunk_seq_length: Optional[int] = None,
        k_chunk_seq_length: Optional[int] = None,
        window_size: int = 0,
        sink_first_chunk: bool = True,
        sink_first_n_chunks: int = 1,
        block_sink_tokens: int = 0,
        magi_softmax_scale: Optional[float] = None,
        magi_auto_range_merge: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.chunk_seq_length: Optional[int] = (
            int(chunk_seq_length) if chunk_seq_length is not None else None
        )
        self.k_chunk_seq_length: Optional[int] = (
            int(k_chunk_seq_length) if k_chunk_seq_length is not None else None
        )
        self.window_size: int = int(window_size)
        self.sink_first_chunk: bool = bool(sink_first_chunk)
        self.sink_first_n_chunks: int = int(sink_first_n_chunks)
        if self.sink_first_n_chunks < 0:
            raise ValueError(
                f"sink_first_n_chunks must be non-negative, got {self.sink_first_n_chunks}."
            )
        self.block_sink_tokens: int = int(block_sink_tokens)
        self.magi_softmax_scale: Optional[float] = (
            float(magi_softmax_scale) if magi_softmax_scale is not None else None
        )
        self.magi_auto_range_merge: bool = bool(magi_auto_range_merge)

    def _resolve_causal_kwargs(
        self, causal_kwargs: Optional[dict]
    ) -> Tuple[int, Optional[int], int, bool, int, int]:
        ck = dict(causal_kwargs) if causal_kwargs else {}
        chunk_seq_length = ck.get("chunk_seq_length", self.chunk_seq_length)
        k_chunk_seq_length = ck.get("k_chunk_seq_length", self.k_chunk_seq_length)
        window_size = int(ck.get("window_size", self.window_size))
        sink_first_chunk = bool(ck.get("sink_first_chunk", self.sink_first_chunk))
        sink_first_n_chunks = int(
            ck.get("sink_first_n_chunks", self.sink_first_n_chunks)
        )
        block_sink_tokens = int(ck.get("block_sink_tokens", self.block_sink_tokens))
        if chunk_seq_length is None:
            raise ValueError(
                "MagiCausalDinoV3SelfAttention requires chunk_seq_length to be set either at construction or via causal_kwargs."
            )
        if sink_first_n_chunks < 0:
            raise ValueError(
                f"sink_first_n_chunks must be non-negative, got {sink_first_n_chunks}."
            )
        return (
            int(chunk_seq_length),
            int(k_chunk_seq_length) if k_chunk_seq_length is not None else None,
            window_size,
            sink_first_chunk,
            sink_first_n_chunks,
            block_sink_tokens,
        )

    def _run_attention_core(
        self, q: Tensor, k: Tensor, v: Tensor, *, causal_kwargs: Optional[dict] = None
    ) -> Tensor:
        (
            chunk_seq_length,
            k_chunk_seq_length,
            window_size,
            sink_first_chunk,
            sink_first_n_chunks,
            block_sink_tokens,
        ) = self._resolve_causal_kwargs(causal_kwargs)
        core = _magi_chunk_causal_core
        if causal_kwargs and causal_kwargs.get("shard") is not None:
            from functools import partial
            from delta3r.training.parallel import causal_attention
            core = partial(causal_attention, causal_kwargs["shard"])
        return core(
            q,
            k,
            v,
            chunk_seq_length=chunk_seq_length,
            k_chunk_seq_length=k_chunk_seq_length,
            window_size=window_size,
            sink_first_chunk=sink_first_chunk,
            sink_first_n_chunks=sink_first_n_chunks,
            block_sink_tokens=block_sink_tokens,
            softmax_scale=self.magi_softmax_scale,
            auto_range_merge=self.magi_auto_range_merge,
        )
