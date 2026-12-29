"""Optional MagiAttention backend for global self-attention with local frame shards."""
from __future__ import annotations

import inspect
import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_to_all_single


def require_magi_api():
    """Check the optional backend before entering the first training step."""
    from wm_common.acceleration.backend import magi_api
    api = magi_api(distributed=True)
    if api is None:
        raise RuntimeError("Incompatible magi_attention.api: missing magi_attn_flex_key or incompatible distributed API. Use parallel.cp_backend=torch.")
    return api


def _repartition(x, length, target, group):
    """Change contiguous shard length without gathering all QKV on every rank.

    Only real positions are exchanged. This maps frame-aligned shards to the
    equal, chunk-aligned ranges of SequentialDispatchAlg (or the inverse).
    """
    source = x.shape[1]
    if source == target:
        return x
    size, rank = dist.get_world_size(group), dist.get_rank(group)

    def overlap(i, j):
        start = max(i * source, j * target)
        end = min((i + 1) * source, (j + 1) * target, length)
        return max(0, end - start)

    send = [overlap(rank, j) for j in range(size)]
    recv = [overlap(i, rank) for i in range(size)]
    data = x[:, :sum(send)].transpose(0, 1).contiguous()
    out = data.new_empty(sum(recv), *data.shape[1:])
    out = all_to_all_single(out, data, output_split_sizes=recv, input_split_sizes=send, group=group)
    pad = out.new_zeros(target - sum(recv), *out.shape[1:])
    return torch.cat((out, pad), dim=0).transpose(0, 1).contiguous()


def attention_key(q, length, group, chunk_size, ranges=None):
    api = require_magi_api()
    size = dist.get_world_size(group)
    pad = api.compute_pad_size(total_seqlen_q=length, cp_size=size, chunk_size=chunk_size)
    qr, kr = ranges if ranges is not None else ([[0, length]], [[0, length]])
    geometry = {}
    if "num_heads_q" in inspect.signature(api.magi_attn_flex_key).parameters:
        geometry = dict(num_heads_q=q.shape[-2], num_heads_kv=q.shape[-2], head_dim=q.shape[-1])
    key = api.magi_attn_flex_key(
        q_ranges=api.AttnRanges.from_ranges(qr),
        k_ranges=api.AttnRanges.from_ranges(kr),
        attn_mask_type=[api.AttnMaskType.FULL] * len(qr),
        total_seqlen_q=length,
        total_seqlen_k=length,
        pad_size=pad,
        chunk_size=chunk_size,
        cp_group_or_mesh=group,
        dist_attn_config=api.DistAttnConfig(
            dispatch_config=api.DispatchConfig(alg=api.SequentialDispatchAlg())
        ),
        **geometry,
    )
    return key, (length + pad) // size


def magi_attention(q, k, v, length, group, chunk_size, *, runtime=None):
    api = require_magi_api()
    key, target = runtime or attention_key(q, length, group, chunk_size)
    packed = _repartition(torch.stack((q, k, v), dim=2), length, target, group)
    outputs = []
    for sample in packed:
        query, key_tensor, value = (t.contiguous() for t in sample.unbind(1))
        out, _ = api.calc_attn(query, key_tensor, value, key)
        outputs.append(out)
    return _repartition(torch.stack(outputs), length, q.shape[1], group)
