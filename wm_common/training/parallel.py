"""Training-only [data, context, sequence] parallelism. No model state lives here."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_to_all_single




@dataclass(frozen=True)
class ParallelConfig:
    sp_size: int = 1
    cp_size: int = 1
    cp_backend: str = "torch"
    magi_chunk_size: int = 512

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in (self.sp_size, self.cp_size, self.magi_chunk_size)):
            raise ValueError("sp_size, cp_size and magi_chunk_size must be positive integers")
        if self.cp_backend not in ("auto", "torch", "magi"):
            raise ValueError("cp_backend must be 'auto', 'torch' or 'magi'")
        if self.cp_backend == "magi" and self.cp_size == 1:
            raise ValueError("MagiAttention requires cp_size > 1")

    @property
    def size(self):
        return self.sp_size * self.cp_size

    def data_layout(self, world_size, rank):
        if world_size % self.size or not 0 <= rank < world_size:
            raise ValueError(f"Invalid rank {rank} or world size {world_size} not divisible by SP × CP = {self.size}")
        return world_size // self.size, rank // self.size

    def initialize(self, num_heads):
        if num_heads % self.sp_size:
            raise ValueError("num_heads must be divisible by sp_size")
        if self.size == 1:
            return None
        if not dist.is_initialized():
            raise RuntimeError("SP/CP requires a distributed trainer with one process per device")
        world, rank = dist.get_world_size(), dist.get_rank()
        self.data_layout(world, rank)
        if self.cp_backend == "magi":
            if dist.get_backend() != "nccl":
                raise RuntimeError("MagiAttention requires CUDA/NCCL. Use cp_backend=torch for Gloo.")
            from wm_common.training.magi import require_magi_api
            require_magi_api()

        # All world ranks create the same subgroups in the same order. In particular
        # these are separate from the DDP/FSDP group used to average model gradients.
        groups = {}
        for start in range(0, world, self.size):
            ranks = list(range(start, start + self.size))
            group = dist.new_group(ranks)
            if rank in ranks:
                groups["frames"] = group
                groups["sp"] = group if self.cp_size == 1 else None
                groups["cp"] = group if self.sp_size == 1 else None
            if self.sp_size > 1 and self.cp_size > 1:
                for i in range(0, self.size, self.sp_size):
                    row = ranks[i:i + self.sp_size]
                    group = dist.new_group(row)
                    if rank in row:
                        groups["sp"] = group
                for i in range(self.sp_size):
                    col = ranks[i::self.sp_size]
                    group = dist.new_group(col)
                    if rank in col:
                        groups["cp"] = group
        return TokenParallel(self, rank % self.size, **groups)


class _Gather(torch.autograd.Function):
    """Gather dimension 1 of a batch, with explicit backward semantics."""

    @staticmethod
    def forward(ctx, x, group, replicated):
        ctx.group, ctx.replicated = group, replicated
        ctx.size = dist.get_world_size(group)
        local = x.transpose(0, 1).contiguous()
        full = local.new_empty(ctx.size * local.shape[0], *local.shape[1:])
        dist.all_gather_into_tensor(full, local, group=group)
        return full.transpose(0, 1)

    @staticmethod
    def backward(ctx, grad):
        if ctx.replicated:
            # Identical full loss (or camera head) on all ranks. DDP/FSDP averages
            # over the *world*, so each local producer must receive size × dL/dx.
            chunk = grad.chunk(ctx.size, dim=1)[dist.get_rank(ctx.group)]
            return chunk * ctx.size, None, None
        # Different local queries/windows consumed each copy. Sum their actual
        # contributions; multiplying one rank's gradient would be incorrect.
        grad = grad.transpose(0, 1).contiguous()
        local = grad.new_empty(grad.shape[0] // ctx.size, *grad.shape[1:])
        dist.reduce_scatter_tensor(local, grad, group=ctx.group)
        return local.transpose(0, 1), None, None


def _exchange(x, group, split, concat):
    """Ulysses: exchange heads for sequence, or the inverse; backward reverses it."""
    size = dist.get_world_size(group)
    chunks = torch.stack(x.chunk(size, dim=split)).contiguous()
    result = all_to_all_single(torch.empty_like(chunks), chunks, group=group)
    return torch.cat(result.unbind(), dim=concat)


@dataclass(frozen=True)
class TokenParallel:
    config: ParallelConfig
    rank: int
    frames: dist.ProcessGroup
    sp: dist.ProcessGroup | None
    cp: dist.ProcessGroup | None

    def sync_batch(self, batch):
        # Sampler indices and loader seeds match, but retries and third-party
        # augmentations may still differ. Broadcast metadata before tensors so
        # optional normals, variable shapes and dataset-specific masks agree.
        src = dist.get_rank() - self.rank
        device = batch["img"].device
        meta = [None]
        if self.rank == 0:
            tensors = {k: (v.shape, v.dtype) for k, v in batch.items() if torch.is_tensor(v)}
            meta[0] = (tensors, {k: v for k, v in batch.items() if k not in tensors})
        dist.broadcast_object_list(meta, src=src, group=self.frames, device=device)
        tensors, synced = meta[0]
        for key, (shape, dtype) in tensors.items():
            value = batch[key].contiguous() if self.rank == 0 else torch.empty(shape, dtype=dtype, device=device)
            dist.broadcast(value, src=src, group=self.frames)
            synced[key] = value
        return synced

    def shard(self, num_frames):
        return FrameShard(self, num_frames)


class FrameShard:
    """Per-forward layout. Only real frames enter attention keys, routing and loss."""

    def __init__(self, parallel, frames):
        self.parallel = parallel
        self.frames = frames
        self.attention_keys = {}
        self.size = parallel.config.size
        self.local = (frames + self.size - 1) // self.size
        self.start = self.local * parallel.rank

    def split(self, x):
        """Select local rows of an input or a full tensor with a SUM-gather producer."""
        local = x[:, self.start:self.start + self.local]
        missing = self.local - local.shape[1]
        if missing:
            local = torch.cat((local, x.new_zeros(x.shape[0], missing, *x.shape[2:])), dim=1)
        return local.contiguous()

    def gather(self, x, *, replicated=True):
        return _Gather.apply(x, self.parallel.frames, replicated)[:, :self.frames].contiguous()

    def attention(self, q, k, v, *, tokens_per_frame, global_block=False):
        """[B, local_sequence, heads, dim] -> same layout; never join batch samples."""
        cfg = self.parallel.config
        length = self.frames * tokens_per_frame
        if cfg.sp_size > 1:
            q, k, v = (_exchange(t, self.parallel.sp, 2, 1) for t in (q, k, v))
        if cfg.cp_backend == "magi" and global_block:
            from wm_common.training.magi import magi_attention
            out = magi_attention(q, k, v, length, self.parallel.cp, cfg.magi_chunk_size)
        else:
            if cfg.cp_size > 1:
                kv = _Gather.apply(torch.stack((k, v), dim=2), self.parallel.cp, False)
                k, v = kv.unbind(2)
            from wm_common.acceleration.attention import dense
            out = dense(q, k[:, :length].contiguous(), v[:, :length].contiguous(), network="worldmirror3")
        return _exchange(out, self.parallel.sp, 1, 2) if cfg.sp_size > 1 else out

    def windows(self, patch, prefix, order, inverse, window, attend):
        """Distribute entire Hilbert windows; keep projection and FFN frame-sharded.

        The reference repeats the last `pad` tokens in its final window. Padding
        to equal *numbers* of windows per rank is separate and discarded entirely.
        """
        b, _, n, c = patch.shape
        length = self.frames * n
        window = length if window <= 0 else min(window, length)
        count = (length + window - 1) // window
        pad = count * window - length
        if pad:
            order = torch.cat((order, order[:, -pad:]), dim=1)
        per_rank = (count + self.size - 1) // self.size * window
        start = self.parallel.rank * per_rank
        index = order[:, start:start + per_rank]
        if index.shape[1] < per_rank:
            index = torch.nn.functional.pad(index, (0, per_rank - index.shape[1]))
        full = self.gather(patch, replicated=False).reshape(b, length, c)
        ordered = full.gather(1, index[..., None].expand(-1, -1, c))
        if prefix is not None:
            prefix = self.gather(prefix, replicated=False).reshape(b, -1, c)
        local = attend(ordered, prefix, None, None, window)
        result = _Gather.apply(local, self.parallel.frames, False)
        idx = self.split(inverse.view(b, self.frames, n)).flatten(1, 2)
        return result.gather(1, idx[..., None].expand(-1, -1, c))
