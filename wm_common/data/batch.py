"""Assemble one batch from the complete plan or a single data shard."""
import numpy as np
import torch

from .plan import packed_step


def load_batch(directory, plan, step, smoke=False, *, ranks=1, reader=None, rank=None):
    steps, samples = plan
    row = steps[step]
    batch_plan = packed_step(plan, step, ranks=ranks, rank=rank, smoke=smoke)
    frames = int(row["n"])
    take, h, w = batch_plan.views, batch_plan.height, batch_plan.width
    if reader is not None and hasattr(reader, "resolve"):
        batch_plan = reader.resolve(plan, batch_plan)
    clips = []
    for slot in batch_plan.slots:
        i = slot.index - int(row["sample_start"])
        selection = samples[slot.index]
        if reader is None:
            path = directory / f"{step}-{i}.pt"
            record = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
            if record["selection_digest"] != selection["selection_digest"].decode("ascii"):
                raise ValueError(f"Selection mismatch in {path}")
            clip = record["clip"]
        else:
            path = f"H5 row {step}, slot {i}"
            if slot.selection is None:
                clip = reader(selection, row, step, i, take)
            else:
                clip = reader.read_slot(batch_plan, slot, reader.index.root / slot.selection.source)
        for key, shape in dict(img=(3, h, w), depthmap=(h, w), valid_mask=(h, w),
                               pts3d=(h, w, 3), camera_intrs=(3, 3), camera_poses=(4, 4)).items():
            if clip[key].shape != (1, frames if reader is None else take, *shape):
                raise ValueError(f"Invalid {key} shape in {path}")
        if "bad_case" in clip and clip["bad_case"].any():
            raise ValueError(f"Bad sample in {path}")
        clips.append(clip)

    return stack_clips(clips, take)


def stack_clips(clips, take):
    """Concatenate one-scene clips, padding only optional normal supervision."""
    keys = ["img"]
    for name in ("depthmap", "valid_mask", "pts3d", "camera_intrs", "camera_poses"):
        if any(name in c for c in clips):
            if not all(name in c for c in clips):
                raise ValueError(f"Group clips by compatible supervision before batching: {name}")
            keys.append(name)
    if any("normals" in c for c in clips):
        reference = next(c["normals"] for c in clips if "normals" in c)
        for c in clips:
            if "normals" not in c:
                c["normals"] = torch.zeros_like(reference)
                c["valid_mask_from_enhanced_normal"] = torch.zeros(reference.shape[:-1], dtype=torch.bool, device=reference.device)
            elif "valid_mask_from_enhanced_normal" not in c:
                c["valid_mask_from_enhanced_normal"] = c["valid_mask"]
        keys.extend(("normals", "valid_mask_from_enhanced_normal"))
    batch = {k: torch.cat([c[k][:, :take] for c in clips]) for k in keys}
    batch["dataset"] = [[c["dataset"][j][0] for c in clips] for j in range(take)]
    return batch


def collate_views(samples):
    # The H5 base has already cropped, aligned and applied each scene's scale
    # (including to points and translations). Never normalize these a second time.
    b, s = len(samples), len(samples[0])
    if not s or any(len(views) != s for views in samples):
        raise ValueError("All scenes in a batch must have the same nonzero view count")
    flat = [view for views in samples for view in views]
    batch = {"dataset": [str(views[0]["dataset"]) for views in samples]}
    for key in ("img", "depthmap", "camera_poses", "camera_intrs", "pts3d", "valid_mask",
                "valid_mask_from_enhanced_normal", "bad_case", "sky_mask", "is_target", "norm_factor"):
        values = torch.utils.data.default_collate([view[key] for view in flat])
        batch[key] = values.reshape(b, s, *values.shape[1:])
    if any("normals" in v for v in flat):
        normals = [v["normals"] if "normals" in v else np.zeros_like(v["pts3d"]) for v in flat]
        batch["normals"] = torch.utils.data.default_collate(normals).reshape_as(batch["pts3d"])
    return batch
