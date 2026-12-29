from __future__ import annotations
from collections import OrderedDict
from typing import List, Optional, Tuple
import torch

from wm_common.acceleration.backend import accepts, magi_api, optional

_WARNED_FFA_DETERMINISTIC = False
_RANGE_TENSOR_CACHE = OrderedDict()
_RANGE_TENSOR_CACHE_MAX = 64


def _ffa_deterministic_requested() -> bool:
    if torch.are_deterministic_algorithms_enabled():
        return True
    enabled = getattr(optional("magi_attention"), "is_deterministic_mode_enable", None)
    return bool(enabled and enabled())


_ATTN_TYPE_FULL = 0
_ATTN_TYPE_CAUSAL = 1


def is_magi_available() -> bool:
    return magi_api() is not None


def magi_import_error() -> Optional[Exception]:
    return None if is_magi_available() else ImportError("Missing compatible MagiAttention FFA")


def _build_chunk_causal_ranges(
    num_frames: int,
    q_chunk_size: int,
    k_chunk_size: int,
    window_size: int,
    sink_first_chunk: bool,
    block_sink_tokens: int,
    sink_first_n_chunks: int = 1,
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]], List[int]]:
    F = int(num_frames)
    Cq = int(q_chunk_size)
    Ck = int(k_chunk_size)
    W = int(window_size)
    SINK_CHUNKS = (
        min(F, max(0, int(sink_first_n_chunks))) if bool(sink_first_chunk) else 0
    )
    BST = max(0, int(block_sink_tokens))
    bst = min(BST, Ck)
    q_ranges: List[Tuple[int, int]] = []
    k_ranges: List[Tuple[int, int]] = []
    attn_types: List[int] = []
    for i in range(F):
        q_lo = i * Cq
        q_hi = (i + 1) * Cq
        if i < SINK_CHUNKS:
            q_ranges.append((q_lo, q_hi))
            k_ranges.append((0, SINK_CHUNKS * Ck))
            attn_types.append(_ATTN_TYPE_FULL)
            continue
        if W <= 0:
            q_ranges.append((q_lo, q_hi))
            k_ranges.append((0, (i + 1) * Ck))
            attn_types.append(_ATTN_TYPE_FULL)
            continue
        win_lo = max(0, i - W + 1)
        if SINK_CHUNKS > 0:
            q_ranges.append((q_lo, q_hi))
            k_ranges.append((0, SINK_CHUNKS * Ck))
            attn_types.append(_ATTN_TYPE_FULL)
        recent_lo = max(win_lo, SINK_CHUNKS)
        if recent_lo <= i:
            q_ranges.append((q_lo, q_hi))
            k_ranges.append((recent_lo * Ck, (i + 1) * Ck))
            attn_types.append(_ATTN_TYPE_FULL)
        for j in range(SINK_CHUNKS, win_lo):
            if bst > 0:
                q_ranges.append((q_lo, q_hi))
                k_ranges.append((j * Ck, j * Ck + bst))
                attn_types.append(_ATTN_TYPE_FULL)
    return (q_ranges, k_ranges, attn_types)


# Cached masks may be saved for backward after an inference-mode call.
@torch.inference_mode(False)
def _build_range_tensors(
    num_frames: int,
    q_chunk_size: int,
    k_chunk_size: int,
    window_size: int,
    sink_first_chunk: bool,
    block_sink_tokens: int,
    batch_size: int,
    device: torch.device,
    sink_first_n_chunks: int = 1,
    query_frame_offset: int = 0,
    query_frames: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    q_t, k_t, types = _build_chunk_causal_ranges(
        num_frames=num_frames,
        q_chunk_size=q_chunk_size,
        k_chunk_size=k_chunk_size,
        window_size=window_size,
        sink_first_chunk=sink_first_chunk,
        sink_first_n_chunks=sink_first_n_chunks,
        block_sink_tokens=block_sink_tokens,
    )
    # K/V cover the full clip while each CP rank owns a contiguous Q interval.
    start = query_frame_offset * q_chunk_size
    Nq = (num_frames if query_frames is None else query_frames) * q_chunk_size
    Nk = int(num_frames) * int(k_chunk_size)
    B = int(batch_size)
    q_rows: List[Tuple[int, int]] = []
    k_rows: List[Tuple[int, int]] = []
    t_rows: List[int] = []
    for b in range(B):
        q_off = b * Nq
        k_off = b * Nk
        for (qs, qe), (ks, ke), tp in zip(q_t, k_t, types):
            if not start <= qs < start + Nq:
                continue
            q_rows.append((qs - start + q_off, qe - start + q_off))
            k_rows.append((ks + k_off, ke + k_off))
            t_rows.append(tp)
    q_ranges = torch.tensor(q_rows, dtype=torch.int32, device=device)
    k_ranges = torch.tensor(k_rows, dtype=torch.int32, device=device)
    attn_type_map: Optional[torch.Tensor]
    if all((tp == _ATTN_TYPE_FULL for tp in t_rows)):
        attn_type_map = None
    else:
        attn_type_map = torch.tensor(t_rows, dtype=torch.int32, device=device)
    return (q_ranges, k_ranges, attn_type_map)


def _cached_range_tensors(
    *,
    num_frames: int,
    q_chunk_size: int,
    k_chunk_size: int,
    window_size: int,
    sink_first_chunk: bool,
    block_sink_tokens: int,
    batch_size: int,
    device: torch.device,
    sink_first_n_chunks: int,
    query_frame_offset: int = 0,
    query_frames: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    key = (
        int(num_frames),
        int(q_chunk_size),
        int(k_chunk_size),
        int(window_size),
        bool(sink_first_chunk),
        int(block_sink_tokens),
        int(batch_size),
        str(device),
        query_frame_offset,
        query_frames,
        int(sink_first_n_chunks),
    )
    cached = _RANGE_TENSOR_CACHE.get(key)
    if cached is not None:
        _RANGE_TENSOR_CACHE.move_to_end(key)
        return cached
    value = _build_range_tensors(
        num_frames=num_frames,
        q_chunk_size=q_chunk_size,
        k_chunk_size=k_chunk_size,
        window_size=window_size,
        sink_first_chunk=sink_first_chunk,
        block_sink_tokens=block_sink_tokens,
        batch_size=batch_size,
        device=device,
        query_frame_offset=query_frame_offset,
        query_frames=query_frames,
        sink_first_n_chunks=sink_first_n_chunks,
    )
    _RANGE_TENSOR_CACHE[key] = value
    if len(_RANGE_TENSOR_CACHE) > _RANGE_TENSOR_CACHE_MAX:
        _RANGE_TENSOR_CACHE.popitem(last=False)
    return value


def magi_chunkwise_causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    chunk_seq_length: int,
    window_size: int = 0,
    sink_first_chunk: bool = True,
    block_sink_tokens: int = 0,
    sink_first_n_chunks: int = 1,
    *,
    k_chunk_seq_length: Optional[int] = None,
    softmax_scale: Optional[float] = None,
    auto_range_merge: bool = False,
    max_seqlen_q: Optional[int] = None,
    query_frame_offset: Optional[int] = None,
) -> torch.Tensor:
    api = magi_api()
    if api is None:
        raise RuntimeError("Install compatible MagiAttention FFA or select torch")
    _ffa_func = api.flex_flash_attn_func
    if q.dim() != 4:
        raise ValueError(f"expected q of shape [B, H, Nq, D], got {tuple(q.shape)}")
    if k.dim() != 4 or v.dim() != 4:
        raise ValueError(
            f"expected k/v of shape [B, H, Nk, D], got k={tuple(k.shape)}, v={tuple(v.shape)}"
        )
    B, H, Nq, D = q.shape
    Bk, Hk, Nk, Dk = k.shape
    if v.shape != k.shape:
        raise ValueError(f"k/v shape mismatch: k={tuple(k.shape)}, v={tuple(v.shape)}")
    if (Bk, Hk, Dk) != (B, H, D):
        raise ValueError(
            f"q/k/v B/H/D mismatch: q={tuple(q.shape)}, k={tuple(k.shape)}. If using GQA, expand K/V before calling."
        )
    Cq = int(chunk_seq_length)
    Ck = int(k_chunk_seq_length) if k_chunk_seq_length is not None else Cq
    if Nq % Cq != 0:
        raise ValueError(f"Nq={Nq} is not divisible by chunk_seq_length={Cq}.")
    if Nk % Ck != 0:
        raise ValueError(f"Nk={Nk} is not divisible by k_chunk_seq_length={Ck}.")
    num_frames_q = Nq // Cq
    num_frames_k = Nk // Ck
    if ((query_frame_offset is None and num_frames_q != num_frames_k)
            or (query_frame_offset or 0) < 0
            or (query_frame_offset or 0) + num_frames_q > num_frames_k):
        raise ValueError(
            f"q and k disagree on num_frames: Nq/Cq={num_frames_q}, Nk/Ck={num_frames_k}."
        )
    num_frames = num_frames_k
    effective_window_size = int(window_size)
    if effective_window_size >= num_frames:
        effective_window_size = 0
    q_packed = q.permute(0, 2, 1, 3).reshape(B * Nq, H, D).contiguous()
    k_packed = k.permute(0, 2, 1, 3).reshape(B * Nk, H, D).contiguous()
    v_packed = v.permute(0, 2, 1, 3).reshape(B * Nk, H, D).contiguous()
    q_ranges, k_ranges, attn_type_map = _cached_range_tensors(
        num_frames=int(num_frames),
        q_chunk_size=Cq,
        k_chunk_size=Ck,
        window_size=effective_window_size,
        sink_first_chunk=bool(sink_first_chunk),
        sink_first_n_chunks=int(sink_first_n_chunks),
        block_sink_tokens=int(block_sink_tokens),
        batch_size=int(B),
        device=q.device,
        query_frame_offset=query_frame_offset or 0,
        query_frames=num_frames_q,
    )
    q_span = Cq if num_frames > 0 and B > 0 else 0
    if effective_window_size <= 0:
        k_span = num_frames * Ck if num_frames > 0 and B > 0 else 0
    else:
        sink_span = (
            min(num_frames, max(0, int(sink_first_n_chunks))) * Ck
            if sink_first_chunk
            else 0
        )
        recent_span = min(num_frames, effective_window_size) * Ck
        k_span = max(sink_span, recent_span, min(max(0, int(block_sink_tokens)), Ck))
    eff_max_seqlen_q = (
        max(q_span, int(max_seqlen_q)) if max_seqlen_q is not None else q_span
    )
    eff_max_seqlen_k = k_span
    if attn_type_map is None:
        attn_type_map = torch.zeros(
            q_ranges.shape[0], dtype=torch.int32, device=q_ranges.device
        )
    _ffa_kwargs = dict(
        q_ranges=q_ranges,
        k_ranges=k_ranges,
        attn_type_map=attn_type_map,
        softmax_scale=softmax_scale,
        auto_range_merge=bool(auto_range_merge),
    )
    if accepts(_ffa_func, "max_seqlen_q", "max_seqlen_k"):
        _ffa_kwargs["max_seqlen_q"] = eff_max_seqlen_q
        _ffa_kwargs["max_seqlen_k"] = eff_max_seqlen_k
    if _ffa_deterministic_requested():
        if accepts(_ffa_func, "deterministic"):
            _ffa_kwargs["deterministic"] = True
        else:
            global _WARNED_FFA_DETERMINISTIC
            if not _WARNED_FFA_DETERMINISTIC:
                _WARNED_FFA_DETERMINISTIC = True
                print(
                    "WARNING: deterministic kernels requested but the installed MagiAttention FFA has no 'deterministic' kwarg; its backward is NOT reproducible.",
                    flush=True,
                )
    try:
        out_packed, _meta = _ffa_func(q_packed, k_packed, v_packed, **_ffa_kwargs)
    except TypeError as exc:
        message = str(exc)
        rejected_hint = (
            "unexpected keyword argument 'max_seqlen_q'" in message
            or "unexpected keyword argument 'max_seqlen_k'" in message
        )
        if not rejected_hint or not any(
            (name in _ffa_kwargs for name in ("max_seqlen_q", "max_seqlen_k"))
        ):
            raise
        _ffa_kwargs.pop("max_seqlen_q", None)
        _ffa_kwargs.pop("max_seqlen_k", None)
        out_packed, _meta = _ffa_func(q_packed, k_packed, v_packed, **_ffa_kwargs)
    out = out_packed.reshape(B, Nq, H, D).permute(0, 2, 1, 3).contiguous()
    return out
