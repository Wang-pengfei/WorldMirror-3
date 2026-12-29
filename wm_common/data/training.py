"""Rank-local packed batches and the consumed position shared by both trainers."""
from dataclasses import asdict, dataclass

from torch.utils.data import DataLoader, Dataset, Sampler

from .batch import load_batch
from .scale import scale_aligned_batch


@dataclass(frozen=True)
class PlanIdentity:
    """Rank-independent so one checkpoint can restore all replicas."""
    fingerprint: str
    batches: int
    replicas: int
    world_size: int
    sp: int = 1
    cp: int = 1
    accumulation: int = 1
    scale_frames: int | str | None = None
    smoke: bool = False

    def __post_init__(self):
        if not self.fingerprint or min(self.batches, self.replicas, self.world_size,
                                       self.sp, self.cp, self.accumulation) < 1:
            raise ValueError("Invalid plan identity or topology")
        # A single Delta3R process may concatenate all stored DP shards.
        if self.world_size != self.replicas * self.sp * self.cp and not (
            self.world_size == 1 and self.sp == self.cp == 1
        ):
            raise ValueError("Inconsistent packed data topology")


class PlanCursor:
    def __init__(self, identity):
        self.identity = identity
        self.consumed = 0

    def advance(self, step):
        if step != self.consumed or step >= self.identity.batches:
            raise ValueError(f"Expected plan step {self.consumed}, got {step}")
        self.consumed += 1

    def state_dict(self):
        return dict(version=1, plan=asdict(self.identity), consumed=self.consumed)

    def restore(self, state, *, expected=None):
        if state.get("version") != 1 or state.get("plan") != asdict(self.identity):
            raise ValueError("Packed plan, topology, accumulation or normalization changed")
        pos = state.get("consumed")
        if type(pos) is not int or not 0 <= pos <= self.identity.batches:
            raise ValueError("Invalid consumed batch count")
        if expected is not None and pos != expected:
            raise ValueError("Checkpoint and packed data cursor disagree")
        if pos != self.identity.batches and pos % self.identity.accumulation:
            raise ValueError("Resume requires a completed gradient accumulation window")
        self.consumed = pos


class PackedBatches(Dataset):
    """One item is already batched. Never shard this dataset a second time."""

    def __init__(self, plan, *, replicas, rank, reader=None, directory=None,
                 scale_frames=None, smoke=False):
        if replicas < 1 or (rank is not None and not 0 <= rank < replicas):
            raise ValueError("Rank outside packed data topology")
        self.plan, self.reader, self.directory = plan, reader, directory
        self.replicas, self.rank = replicas, rank
        self.scale_frames, self.smoke = scale_frames, smoke

    def __len__(self):
        return len(self.plan[0])

    def __getitem__(self, step):
        batch = load_batch(self.directory, self.plan, step, self.smoke, ranks=self.replicas,
                           rank=self.rank, reader=self.reader)
        if self.scale_frames is not None:
            scale_aligned_batch(batch, self.scale_frames)
        return batch


class _Remaining(Sampler):
    def __init__(self, cursor, stop):
        self.cursor = cursor
        self.stop = stop

    def __iter__(self):
        return iter(range(self.cursor.consumed, len(self)))

    def __len__(self):
        # Lightning tracks completed batches against the full epoch length.
        return self.stop


class PackedLoader(DataLoader):
    """Worker prefetch advances the sampler only. Count only batches delivered to the trainer."""

    def __init__(self, dataset, *, identity, require_resume=False, restored_steps=None, stop=None, **kwargs):
        self.cursor = PlanCursor(identity)
        self.require_resume = require_resume
        self.restored_steps = restored_steps
        # Bound worker requests to this invocation, keeping the full plan in checkpoints.
        stop = identity.batches if stop is None else stop
        if not 0 <= stop <= identity.batches:
            raise ValueError("Stop outside packed plan")
        super().__init__(dataset, batch_size=None, sampler=_Remaining(self.cursor, stop), **kwargs)

    def state_dict(self):
        return self.cursor.state_dict()

    def load_state_dict(self, state_dict):
        expected = None
        if self.restored_steps is not None:
            spec = self.cursor.identity
            steps = self.restored_steps
            if steps < 0 or steps > (spec.batches + spec.accumulation - 1) // spec.accumulation:
                raise ValueError("Optimizer step outside packed plan")
            expected = min(steps * spec.accumulation, spec.batches)
        self.cursor.restore(state_dict, expected=expected)
        self.require_resume = False

    def __iter__(self):
        if self.require_resume:
            raise ValueError("No packed cursor in checkpoint. Use train.pretrained for initialization.")
        if self.cursor.consumed >= len(self):
            return
        for step, batch in enumerate(super().__iter__(), self.cursor.consumed):
            self.cursor.advance(step)
            yield batch
