"""Chunk planning for long-sequence inference."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Sequence

WINDOW_SIZE = 64
OVERLAP = 16

__all__ = ['ChunkSpec', 'plan_chunks', 'describe_plan']


@dataclass
class ChunkSpec:
    """One chunk of the sequence."""
    index: int
    indices: List[int]
    shared_prev: List[int] = field(default_factory=list)

    @property
    def size(self) -> int:
        return len(self.indices)

    @property
    def start(self) -> int:
        return self.indices[0]

    @property
    def end(self) -> int:
        """Exclusive end (only meaningful for contiguous chunks)."""
        return self.indices[-1] + 1

    def local_index(self, global_index: int) -> int:
        """Position of ``global_index`` inside this chunk."""
        try:
            return self.indices.index(global_index)
        except ValueError as exc:
            raise KeyError(
                f'frame {global_index} is not in chunk {self.index} ({self.indices[0]}..{self.indices[-1]})') from exc


def plan_chunks(num_frames: int, chunk_size: int, overlap: int = 1) -> List[ChunkSpec]:
    """Split ``range(num_frames)`` into overlapping contiguous chunks."""
    if num_frames < 1:
        raise ValueError(f'num_frames must be >= 1, got {num_frames}')
    if chunk_size < 2:
        raise ValueError(f'chunk_size must be >= 2, got {chunk_size}')
    if overlap < 1:
        raise ValueError(f'overlap must be >= 1, got {overlap}')
    if overlap >= chunk_size:
        raise ValueError(f'overlap ({overlap}) must be < chunk_size ({chunk_size})')
    if num_frames <= chunk_size:
        return [ChunkSpec(index=0, indices=list(range(num_frames)))]
    stride = chunk_size - overlap
    starts: List[int] = []
    s = 0
    while True:
        starts.append(s)
        if s + chunk_size >= num_frames:
            break
        s += stride
    specs: List[ChunkSpec] = []
    for i, st in enumerate(starts):
        idx = list(range(st, min(st + chunk_size, num_frames)))
        if len(idx) <= overlap:
            raise ValueError(
                f'chunk {i} would hold {len(idx)} frame(s), not more than the overlap ({overlap}); this indicates a planning bug')
        shared: List[int] = []
        if specs:
            prev = set(specs[-1].indices)
            shared = [g for g in idx if g in prev]
            if not shared:
                raise ValueError(
                    f'chunk {i} does not share any frame with chunk {i - 1}; increase --overlap or --chunk-size')
        specs.append(ChunkSpec(index=i, indices=idx, shared_prev=shared))
    return specs


def describe_plan(specs: Sequence[ChunkSpec]) -> str:
    """Human-readable one-line-per-chunk summary (for logging)."""
    lines = [f'{len(specs)} chunk(s):']
    for sp in specs:
        shared = f' shared_prev={sp.shared_prev[0]}..{sp.shared_prev[-1]}' if sp.shared_prev else ''
        lines.append(f'  [{sp.index}] frames {sp.start}..{sp.end - 1} (n={sp.size}){shared}')
    return '\n'.join(lines)
