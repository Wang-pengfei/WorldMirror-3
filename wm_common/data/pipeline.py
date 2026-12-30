"""Compile, inspect and replay single-stream H5 selections for either training preset."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DistributedSampler

from .batch import stack_clips
from .sampler.dynamic import TokenBasedDynamicBatchSampler
from .plan import Slot, resolve_scenes
from .reader import ClipDecoder
from .scale import normalize_geometry
from .schema import validate_batch
from .storage.frames import FrameReader
from .storage.handles import open_readonly
from .storage.schema import identify


def preflight(roots, scenes):
    """Check each declared stream before scheduling work. Do not decode pixels."""
    checked = set()
    for scene in scenes:
        key = scene.source, scene.scene, scene.stream, scene.frames, scene.policy
        if key in checked:
            continue
        checked.add(key)
        label = f"{scene.source}/{scene.scene}"
        if scene.source not in roots:
            raise ValueError(f"{label}: missing source root")
        root = Path(roots[scene.source]).resolve()
        path = (root / scene.scene).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"{label}: scene outside dataset root")
        required = scene.policy.required_inputs
        try:
            with open_readonly(path) as file:
                identify(file, scene.source)
                group = file[scene.stream] if scene.stream else file
                normals = bool(required & {"normals", "enhanced_normals"})
                reader = FrameReader(group, normals=normals,
                                     depth="depth" in required or (normals and scene.source == "midair"))
                fields = [reader.rgb]
                if reader.depth is not None:
                    fields.append(reader.depth)
                if "camera" in required:
                    fields.extend([group["intrinsics"], group["poses"]])
                if normals:
                    if reader.normal is None or ("enhanced_normals" in required and not reader.enhanced):
                        raise ValueError("missing required normals")
                    fields.append(reader.normal)
                if any(len(field) != scene.frames for field in fields):
                    raise ValueError("inconsistent frame count")
        except (OSError, KeyError, ValueError) as error:
            raise ValueError(f"{label}: {error}") from error


class Pipeline:
    """A plan fixes frame IDs and stochastic seeds. Policies control the requested outputs."""

    def __init__(self, roots, policies):
        self.roots = dict(roots)
        self.policies = dict(policies)
        self.decoder = ClipDecoder()

    def schedule(self, scenes, *, seed, epoch=0, rank=0, replicas=1, quotas=None,
                 start_batch=0, **budget):
        """Interleave complete per-source batches. Quotas count global samples before DP padding."""
        scenes = tuple(scenes)
        groups = {}
        for index, scene in enumerate(scenes):
            groups.setdefault(scene.source, []).append(index)
        if not groups or (quotas is not None and set(quotas) != set(groups)):
            raise ValueError("Supply one quota for each nonempty source")
        if min(epoch, seed, start_batch) < 0 or not 0 <= rank < replicas:
            raise ValueError("Invalid epoch, seed, cursor or data rank")
        rng = np.random.default_rng([seed, epoch])
        requests = []
        for source, indices in groups.items():
            count = len(indices) if quotas is None else quotas[source]
            if type(count) is not int or count < 1:
                raise ValueError(f"{source}: quota must be a positive integer")
            # All replicas form the same global permutations and interleave in the same order.
            order = []
            while len(order) < count:
                order.extend(rng.permutation(indices).tolist()[:count - len(order)])
            shard = DistributedSampler(order, num_replicas=replicas, rank=rank, shuffle=False)
            single = scenes[indices[0]].policy.selection == "single"
            try:
                sampler = TokenBasedDynamicBatchSampler(
                    None if single else shard, sv_sampler=shard if single else None, **budget
                )
                sampler.set_epoch(epoch)
                for batch in sampler.plans():
                    slots = tuple(Slot(order[item.index]) for item in batch.slots)
                    requests.append(replace(batch, slots=slots))
            except ValueError as error:
                raise ValueError(f"{source}: {error}") from error
        rng.shuffle(requests)
        if start_batch > len(requests):
            raise ValueError("Cursor beyond epoch")
        requests = (replace(request, step=i) for i, request in enumerate(requests)
                    if i >= start_batch)
        return self.compile(requests, scenes, seed=seed)

    def stream(self, requests, scenes, *, seed):
        """Resolve requests lazily for large or open-ended streams."""
        scenes = tuple(scenes)
        preflight(self.roots, scenes)
        for scene in scenes:
            if self.policies.get(scene.source) != scene.policy:
                raise ValueError(f"{scene.source}/{scene.scene}: inconsistent source policy")

        def generate():
            for request in requests:
                batch = resolve_scenes(request, scenes, seed)
                signatures = set()
                for slot in batch.slots:
                    policy = self.policies[slot.selection.source]
                    signatures.add((policy.required_inputs & {"camera", "depth"},
                                    policy.needs_points))
                if len(signatures) != 1:
                    names = [slot.selection.source for slot in batch.slots]
                    raise ValueError(f"{names}: incompatible supervision in step {batch.step}")
                yield batch
        return generate()

    def compile(self, requests, scenes, *, seed):
        """Freeze an epoch so invalid selections fail before any training step."""
        return tuple(self.stream(requests, scenes, seed=seed))

    def replay(self, plan, *, check=False):
        clips, factors, labels = [], [], []
        targets = torch.zeros((len(plan.slots), plan.views), dtype=torch.bool)
        for pos, slot in enumerate(plan.slots):
            sel = slot.selection
            if sel is None:
                raise ValueError("Resolve scene indices before replay")
            policy = self.policies[sel.source]
            clip = self.decoder.read_slot(plan, slot, self.roots[sel.source], policy)
            if check:
                validate_batch(clip, policy)
            clip = normalize_geometry(clip, policy.scale)
            factors.append(clip["norm_factor"] if "norm_factor" in clip else torch.ones(1))
            targets[pos, list(sel.targets)] = True
            labels.append(sel.source)
            clips.append(clip)
        batch = stack_clips(clips, plan.views)
        batch.update(dataset=labels, is_target=targets, norm_factor=torch.cat(factors))
        return batch
