"""Source-independent dynamic H5 mixing, batching and worker-prefetch recovery."""
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from torch.utils.data import DataLoader, Dataset, DistributedSampler

from .batch import collate_views
from .sampler.dynamic import TokenBasedDynamicBatchSampler
from .image import ImageAugmentation
from .mixture import AddedDataset


def build_mixture(
    build_dataset,
    entries: Sequence[Dict[str, Any]],
    defaults: Dict[str, Any],
) -> Optional[Dataset]:
    datasets_list: List[Dataset] = []
    aug_cfg = defaults.get("augmentation")
    transform = ImageAugmentation(**aug_cfg) if isinstance(aug_cfg, dict) else None

    max_views = int(defaults.get("num_views", 64))
    init_views = int(defaults.get("init_num_views", max_views))
    if not 1 <= init_views <= max_views:
        raise ValueError("Expected 1 <= init_num_views <= num_views")

    for entry in entries:
        root = str(Path(entry["root"]).expanduser())
        if not Path(root).exists():
            raise FileNotFoundError(
                f"Dataset '{entry['name']}' root does not exist: {root}. "
                "Set DATA_ROOT, override paths, or select packed datasets with data.include=[scannet]."
            )
        kwargs = {
            "split": defaults.get("split", "train"),
            "patch_size": int(defaults.get("patch_size", 16)),
            "num_views": init_views,
            "resolution": tuple(defaults.get("resolution", (512, 384))),
            "aug_crop": float(defaults.get("aug_crop", 0.77)),
            "seq_aug_crop": float(defaults.get("seq_aug_crop", 0.5)),
            "transform": transform,
            "ROOT": root,
        }
        kwargs.update(entry.get("kwargs", {}))
        if not defaults.get("use_enhanced_labels", True):
            for key in ("depth_enhancement", "normal_enhancement"):
                if key in kwargs:
                    kwargs[key] = False
        ds = build_dataset(entry["name"], **kwargs)
        if init_views < max_views:
            ds.configure_dynamic_view_sampling(max_views, mode="tier_floor_repeat")
        # Some loaders set nvs_sample directly on each view, hence both switches.
        ds._disable_nvs_sampling = True
        if hasattr(ds, "nvs_sample"):
            ds.nvs_sample = False
        if not len(ds):
            raise ValueError(f"No usable samples for {entry['name']} at {root}; check split and num_views")
        repeat = int(entry.get("samples_per_epoch", 0))
        if repeat < 0:
            raise ValueError(f"{entry['name']}: samples_per_epoch cannot be negative")
        datasets_list.append(repeat @ ds if repeat else ds)

    if not datasets_list:
        return None
    return datasets_list[0] if len(datasets_list) == 1 else AddedDataset(datasets_list)


class DynamicLoader(DataLoader):
    """Checkpoint delivered batches, not the sampler's prefetched indices."""

    _resume = None
    _consumed = 0

    def state_dict(self):
        if self._resume is not None:
            return dict(self._resume)
        return {"epoch": self.batch_sampler.epoch, "consumed": self._consumed,
                "sequence_version": self.batch_sampler.sequence_version}

    def load_state_dict(self, state_dict):
        epoch, consumed = state_dict.get("epoch"), state_dict.get("consumed")
        if type(epoch) is not int or epoch < 0 or type(consumed) is not int or consumed < 0:
            raise ValueError("Invalid native H5 cursor or incompatible data mode")
        version = state_dict.get("sequence_version", 1)
        if type(version) is not int or version not in (1, 2):
            raise ValueError(f"Unsupported H5 sampler sequence version: {version}")
        self.batch_sampler.set_epoch(epoch)
        if consumed > len(self.batch_sampler):
            raise ValueError("Native H5 cursor outside epoch")
        self.batch_sampler.sequence_version = version
        self._resume = dict(state_dict, sequence_version=version)

    def __iter__(self):
        state, self._resume = self._resume, None
        self._consumed = state["consumed"] if state and state["epoch"] == self.batch_sampler.epoch else 0
        self.batch_sampler.start_batch = self._consumed
        for batch in super().__iter__():
            self._consumed += 1
            yield batch


def native_loader(multi, single, *, dataset, layout, defaults, sampler, **options):
    """Shard logical indices once per data replica and draw shapes per epoch."""
    replicas, rank = layout

    def shard(dataset):
        if dataset is None:
            return None
        return DistributedSampler(dataset, num_replicas=replicas, rank=rank, shuffle=True)

    batches = TokenBasedDynamicBatchSampler(
        shard(multi), sv_sampler=shard(single),
        max_view_size=int(defaults.get("num_views", 64)),
        patch_size=int(defaults.get("patch_size", 16)),
        **sampler,
    )
    options["collate_fn"] = collate_views
    return DynamicLoader(dataset, batch_sampler=batches, **options)
