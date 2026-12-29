"""Frame-causal attention over the shared [data, context, sequence] mesh."""
import torch
import torch.nn.functional as F

from wm_common.training.parallel import _Gather, _exchange
from delta3r.models.layers.dinov3.attention import _magi_chunk_causal_core


def _distributed_causal(shard, q, k, v, options):
    from delta3r.models.layers.dinov3.attention_magi import _build_chunk_causal_ranges
    from wm_common.training.magi import attention_key, magi_attention

    par = shard.parallel
    width = options["chunk_seq_length"]
    if options.get("k_chunk_seq_length") not in (None, width) or options.get("softmax_scale") is not None:
        raise ValueError("Distributed Magi requires equal frame widths and default softmax scale")
    mask = (shard.frames, width, width, options["window_size"], options["sink_first_chunk"],
            options["block_sink_tokens"], options["sink_first_n_chunks"])
    length = shard.frames * width
    chunk = par.config.magi_chunk_size
    original = q.dtype
    dtype = original if original in (torch.float16, torch.bfloat16) else torch.bfloat16
    q, k, v = (t.transpose(1, 2).to(dtype) for t in (q, k, v))
    if mask not in shard.attention_keys:
        qr, kr, _ = _build_chunk_causal_ranges(*mask)
        ranges = (list(map(list, qr)), list(map(list, kr)))
        shard.attention_keys[mask] = attention_key(q, length, par.cp, chunk, ranges)
    out = magi_attention(q, k, v, length, par.cp, chunk, runtime=shard.attention_keys[mask])
    return out.transpose(1, 2).to(original)


def causal_attention(shard, q, k, v, **options):
    # Input layout [batch, heads, local tokens, head dim]. Exchange complete
    # frames for a subset of heads within each context partition.
    par = shard.parallel
    cfg = par.config
    if cfg.sp_size > 1:
        qkv = _exchange(torch.stack((q, k, v), dim=3), par.sp, 1, 2)
        q, k, v = qkv.unbind(3)
    if cfg.cp_backend == "magi":
        out = _distributed_causal(shard, q, k, v, options)
        return _exchange(out, par.sp, 2, 1) if cfg.sp_size > 1 else out
    width = options["chunk_seq_length"]
    offset = (par.rank // cfg.sp_size) * shard.local * cfg.sp_size
    if cfg.cp_size > 1:
        kv = torch.stack((k, v), dim=3).transpose(1, 2)
        kv = _Gather.apply(kv, par.cp, False).transpose(1, 2)
        k, v = kv.unbind(3)
    size = q.size(2)
    length = shard.frames * width
    valid = min(size, max(0, length - offset * width))
    if valid:
        out = _magi_chunk_causal_core(
            q[:, :, :valid], k[:, :, :length], v[:, :, :length],
            query_frame_offset=offset, **options,
        )
        out = F.pad(out, (0, 0, 0, size - valid))
    else:
        # Padding-only ranks still participate in the KV gradient reduction.
        out = q * 0 + (k.sum() + v.sum()) * 0
    if cfg.sp_size > 1:
        out = _exchange(out, par.sp, 2, 1)
    return out
