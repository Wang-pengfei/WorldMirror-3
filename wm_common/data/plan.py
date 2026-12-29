"""One per-replica record for indexed requests and explicit physical frame replay."""
from dataclasses import asdict, dataclass, replace
import json

import numpy as np

from .schema import Selection
from .config import DataPolicy
from .sampling import temporal, sample_unique_first
from .streaming_covis import StreamingCovisGraph, sample_streaming_frontier_resilient


@dataclass(frozen=True)
class Slot:
    index: int                       # Original packed row or mixture index
    selection: Selection | None = None
    stream: str | None = None
    color_seed: int | None = None
    digest: str | None = None
    ref_width: int | None = None
    ref_height: int | None = None
    mode: str = "temporal"


@dataclass(frozen=True)
class BatchPlan:
    step: int
    rank: int
    width: int
    height: int
    views: int
    inputs: int
    slots: tuple[Slot, ...]
    epoch: int = 0
    ratio: float | None = None
    pixels: int | None = None

    def __post_init__(self):
        object.__setattr__(self, "slots", tuple(self.slots))
        if min(self.step, self.rank, self.epoch) < 0 or min(self.width, self.height) < 1:
            raise ValueError("Invalid batch position or resolution")
        if not self.slots or not 1 <= self.inputs <= self.views:
            raise ValueError("Expected a nonempty batch with at least one input view")
        for item in self.slots:
            if item.index < 0:
                raise ValueError("Negative sample index")
            sel = item.selection
            if sel is not None and (len(sel.indices) != self.views or
                                    len(sel.targets) != self.views - self.inputs):
                raise ValueError(f"{sel.source}/{sel.scene}: incompatible view or target count")

            if sel is not None:
                targets = set(sel.targets)
                inputs = {idx for i, idx in enumerate(sel.indices) if i not in targets}
                if any(sel.indices[t] in inputs for t in targets):
                    raise ValueError(f"{sel.source}/{sel.scene}: target overlaps an input")
                if item.mode == "single" and self.views != 1:
                    raise ValueError(f"{sel.source}/{sel.scene}: expected one view")

    def native_indices(self):
        """Compatibility adapter for native datasets that select inside a worker."""
        if self.ratio is None or self.pixels is None:
            raise ValueError("No native aspect or pixel request")
        return [(s.index, self.ratio, (self.views, self.inputs), self.pixels) for s in self.slots]

    def resolve(self, resolver):
        """Bind each logical index once. Already bound plans need no sampler or graph."""
        return replace(self, slots=tuple(
            s if s.selection is not None else resolver(self, pos, s.index)
            for pos, s in enumerate(self.slots)
        ))

    def dumps(self):
        if any(s.selection is None for s in self.slots):
            raise ValueError("Resolve scene indices before exporting a plan")
        return json.dumps(dict(version=1, **asdict(self)), sort_keys=True, allow_nan=False)

    @classmethod
    def loads(cls, text):
        data = json.loads(text)
        if data.pop("version") != 1:
            raise ValueError("Unknown batch plan version")
        slots = []
        for row in data.pop("slots"):
            slots.append(Slot(selection=Selection(**row.pop("selection")), **row))
        return cls(slots=tuple(slots), **data)


def packed_step(plan, step, *, ranks=1, rank=None, smoke=False):
    """Expose the archived memory map without rewriting it or changing DP order."""
    steps, samples = plan
    step = int(step)
    if ranks < 1 or (rank is not None and not 0 <= rank < ranks):
        raise ValueError("Rank outside plan topology")
    if not 0 <= step < len(steps):
        raise IndexError(f"Invalid plan step {step}")
    row = steps[step]
    local = int(row["samples_per_dp"])
    start = int(row["sample_start"]) + (rank or 0) * local
    count = 1 if smoke else local * (ranks if rank is None else 1)
    frames = int(row["n"])
    if local < 1 or start < 0 or start + count > len(samples) or frames < 2:
        raise ValueError(f"Invalid plan row {step}")
    take = min(8, frames) if smoke else frames
    return BatchPlan(step, rank or 0, int(row["width"]), int(row["height"]), take, take,
                     tuple(Slot(i) for i in range(start, start + count)))


@dataclass(frozen=True)
class SceneRequest:
    """One entry in a weighted or distributed index. Paths are relative to the source root."""
    source: str
    scene: str
    frames: int
    policy: DataPolicy
    stream: str | None = None
    graph: StreamingCovisGraph | None = None
    anchor: int | None = None
    min_inputs: int = 1
    repeat: bool = True
    stride: int = 10
    ordered: bool | None = None

    def __post_init__(self):
        label = f"{self.source}/{self.scene}"
        if not isinstance(self.policy, DataPolicy):
            raise TypeError(f"{label}: expected a DataPolicy")
        if self.frames < 1 or not 1 <= self.min_inputs <= self.frames or self.stride < 1:
            raise ValueError(f"{label}: invalid scene length, minimum inputs or stride")
        if self.anchor is not None and not 0 <= self.anchor < self.frames:
            raise ValueError(f"{label}: anchor outside scene")
        if self.policy.selection == "temporal" and self.ordered is False:
            raise ValueError(f"{label}: temporal sampling needs an ordered stream")
        if self.policy.selection == "covisible" and self.graph is None:
            raise ValueError(f"{label}: missing covisibility graph")
        if self.graph is not None:
            ids = self.graph.node_ids
            if not len(ids) or ids.min() < 0 or ids.max() >= self.frames:
                raise ValueError(f"{label}: covisibility graph outside scene")
        if self.policy.selection == "single" and self.min_inputs != 1:
            raise ValueError(f"{label}: single view cannot supply multiple inputs")

    def select(self, plan, pos, index, seed):
        rng = np.random.default_rng(seed)
        n = plan.views
        mode = self.policy.selection
        label = f"{self.source}/{self.scene}"
        if plan.inputs < self.min_inputs or (not self.repeat and n > self.frames):
            raise ValueError(f"{label}: insufficient views")
        if mode == "single":
            if n != 1:
                raise ValueError(f"{label}: single selection needs one view")
            ids = [self.anchor if self.anchor is not None else int(rng.integers(self.frames))]
        elif mode == "temporal":
            start = self.anchor if self.anchor is not None else int(rng.integers(max(1, self.frames - n + 1)))
            ids = temporal(self.frames, start, n, rng, 0.9, self.stride)
        elif mode == "unordered":
            ids = sample_unique_first(range(self.frames), n, rng, strict=not self.repeat, label=label)
        else:
            anchor = self.graph.node_index(self.anchor) if self.anchor is not None else None
            if self.anchor is not None and anchor is None:
                raise ValueError(f"{label}: missing anchor in graph")
            nodes = sample_streaming_frontier_resilient(
                self.graph, n, rng, anchor_node=anchor, min_score=0.1,
                allow_repeat=self.repeat, pad_repeat=self.repeat, balanced_repeat=True)
            if not nodes:
                raise ValueError(f"{label}: insufficient covisible views")
            ids = [int(self.graph.node_ids[i]) for i in nodes]
        selection = Selection(self.source, self.scene, tuple(map(int, ids)), seed, pos,
                              tuple(range(plan.inputs, n)))
        selection.check_indices(self.policy, self.frames, self.min_inputs)
        return Slot(index, selection, self.stream, seed, mode=mode)


def resolve_scenes(plan, scenes, seed):
    """Resolve either fixed or dynamically budgeted indices with rank-local RNGs."""
    def bind(batch, pos, index):
        if index >= len(scenes):
            raise ValueError(f"Step {batch.step}: unknown scene index {index}")
        state = np.random.SeedSequence([seed, batch.epoch, batch.step, batch.rank, pos, index])
        return scenes[index].select(batch, pos, index, int(state.generate_state(1)[0]))
    return plan.resolve(bind)
