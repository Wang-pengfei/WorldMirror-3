"""Clean LightningDataModule connecting public H5 datasets and synthetic smoke data to WorldMirror 3."""
from __future__ import annotations

import hashlib
import json
import math
import random
from functools import partial
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from wm_common.data.scale import scene_scale
from wm_common.training.parallel import ParallelConfig


def _default_worker_init_fn(worker_id: int) -> None:
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)


def normalize_scene_batch(batch: Dict[str, Any], normalize: bool = True) -> Dict[str, Any]:
    """Add geometry for synthetic views, matching H5's mean valid point distance."""
    from wm_common.utils.camera import closed_form_inverse_se3
    from worldmirror3.models.utils.geometry import depth_to_world_coords_points
    from worldmirror3.training.losses.utils import Depth2Normal
    c2w = batch["camera_poses"].float()
    depth = batch["depthmap"].float()
    valid = batch["valid_mask"].bool() & torch.isfinite(depth) & (depth > 0)
    depth = depth.masked_fill(~valid, 0)
    intr = batch["camera_intrs"].float().flatten(0, 1)
    if normalize:
        c2w = closed_form_inverse_se3(c2w[:, 0])[:, None] @ c2w
    points, _, _ = depth_to_world_coords_points(depth.flatten(0, 1), c2w.flatten(0, 1), intr)
    points = points.reshape(*depth.shape, 3)
    normals, _ = Depth2Normal()(depth.flatten(0, 1), intr, valid.flatten(0, 1))
    normals = normals.permute(0, 2, 3, 1).reshape_as(points)
    if normalize:
        scale = scene_scale(points, valid).clamp_min(1e-8)
        c2w[..., :3, 3] /= scale[:, None, None]
        points = points / scale[:, None, None, None, None]
        depth = depth / scale[:, None, None, None]
    return dict(batch, camera_poses=c2w, depthmap=depth, valid_mask=valid, pts3d=points,
                normals=normals, valid_mask_from_enhanced_normal=torch.zeros_like(valid))


def collate_multiview_views(samples: List[Any], normalize_scene: bool = True) -> Dict[str, Any]:
    """Collate either list-of-view dicts (from H5 MultiViewDataset) or pre-stacked scene dicts."""
    if isinstance(samples[0], dict):
        return normalize_scene_batch(torch.utils.data.default_collate(samples), normalize_scene)

    from wm_common.data.batch import collate_views
    return collate_views(samples)


class SyntheticMultiViewDataset(Dataset):
    """Self-contained synthetic pinhole scene dataset for zero-download smoke testing."""

    def __init__(
        self,
        num_samples: int = 32,
        num_views: int = 4,
        image_hw: Sequence[int] = (224, 224),
        seed: int = 42,
    ) -> None:
        self.num_samples = int(num_samples)
        self.num_views = int(num_views)
        self.h, self.w = int(image_hw[0]), int(image_hw[1])
        self.seed = int(seed)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rng = np.random.default_rng(self.seed + idx)
        h, w, s = self.h, self.w, self.num_views
        fx = fy = float(max(h, w)) * 0.9
        cx, cy = w * 0.5, h * 0.5
        K = torch.tensor([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=torch.float32)

        # Render consistent plane z = z0 + a*x + b*y across S circular camera viewpoints
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h), torch.linspace(-1.0, 1.0, w), indexing="ij"
        )
        imgs, depths, masks, poses, intrs = [], [], [], [], []
        radius = float(rng.uniform(0.3, 0.8))
        base_z = float(rng.uniform(2.0, 3.5))
        for k in range(s):
            angle = 2.0 * math.pi * k / max(s, 1) * 0.15
            ca, sa = math.cos(angle), math.sin(angle)
            c2w = torch.eye(4, dtype=torch.float32)
            c2w[0, 0], c2w[0, 2] = ca, sa
            c2w[2, 0], c2w[2, 2] = -sa, ca
            c2w[0, 3] = radius * math.sin(angle)
            c2w[1, 3] = 0.05 * k
            c2w[2, 3] = radius * (1.0 - math.cos(angle))

            r = 0.5 + 0.4 * torch.sin(3.0 * xx + angle)
            g = 0.5 + 0.4 * torch.cos(3.0 * yy - angle)
            b = 0.5 + 0.3 * torch.sin(2.0 * (xx + yy))
            img = torch.stack([r, g, b], dim=0).clamp(0.0, 1.0)
            depth = (base_z + 0.3 * xx - 0.2 * yy + 0.05 * k).clamp(min=0.5)
            imgs.append(img)
            depths.append(depth)
            masks.append(torch.ones((h, w), dtype=torch.bool))
            poses.append(c2w)
            intrs.append(K)

        return {
            "img": torch.stack(imgs, dim=0),
            "depthmap": torch.stack(depths, dim=0),
            "valid_mask": torch.stack(masks, dim=0),
            "camera_poses": torch.stack(poses, dim=0),
            "camera_intrs": torch.stack(intrs, dim=0),
            "dataset": "synthetic",
        }


class WorldMirrorDataModule(LightningDataModule):
    """Unified DataModule supporting public H5 mixtures and synthetic smoke tests."""

    def __init__(
        self,
        mode: str = "h5",
        batch_size: int = 1,
        num_workers: int = 4,
        pin_memory: bool = True,
        normalize_scene: bool = True,
        defaults: Optional[Dict[str, Any]] = None,
        train_datasets: Sequence[Dict[str, Any]] = (),
        single_view_train_datasets: Sequence[Dict[str, Any]] = (),
        val_datasets: Sequence[Dict[str, Any]] = (),
        synthetic_cfg: Optional[Dict[str, Any]] = None,
        sampler: Optional[Dict[str, Any]] = None,
        include: Optional[Sequence[str]] = None,
        seed: int = 42,
        prefetch_factor: int = 2,
        parallel_cfg: Optional[ParallelConfig] = None,
        packed_run: Optional[str] = None,
        require_packed_resume: bool = False,
        network: str = "worldmirror3",
        weights: Optional[Dict[str, int]] = None,
    ) -> None:
        super().__init__()
        self.parallel_cfg = parallel_cfg or ParallelConfig()
        self.network = network
        self.mode = str(mode)
        self.packed_run = packed_run
        self.require_packed_resume = require_packed_resume
        self.batch_size = int(batch_size)
        self.num_workers = int(num_workers)
        self.pin_memory = bool(pin_memory)
        self.normalize_scene = bool(normalize_scene)
        self.defaults = dict(defaults or {})
        self.train_entries = list(train_datasets)
        if weights is not None:
            from wm_common.data.registry import canonical

            if self.mode != "h5" or not weights or any(type(w) is not int or w <= 0 for w in weights.values()):
                raise ValueError("Expected positive integer H5 sample counts")
            entries = {canonical(e.get("id", e["name"])): e for e in self.train_entries}
            missing = weights.keys() - entries.keys()
            if missing:
                raise ValueError(f"Missing H5 entries for {sorted(missing)}")
            # Resolve the mixture before filtering and hashing the resume state.
            self.train_entries = [
                dict(entries[key], samples_per_epoch=count) for key, count in weights.items()
            ]
        self.single_entries = list(single_view_train_datasets)
        self.val_entries = list(val_datasets)
        self.synthetic_cfg = dict(synthetic_cfg or {})
        self.sampler_cfg = dict(sampler or {})
        self.seed = int(seed)
        self.prefetch_factor = int(prefetch_factor)
        if isinstance(include, str):
            raise TypeError("Use a list, e.g. data.include=[scannet]")
        self.include = set(include or [])
        self.multi_dataset = self.single_dataset = None
        self.train_dataset: Optional[Dataset] = None
        self.val_dataset: Optional[Dataset] = None

    def state_dict(self):
        # Loader state records progress. Validate its interpretation independently
        # of rank, prefetch depth and the number of workers.
        if self.mode != "h5":
            return {"mode": self.mode}
        recipe = [self._selected(self.train_entries), self._selected(self.single_entries),
                  self.defaults, self.sampler_cfg, self.seed]
        fingerprint = hashlib.sha256(json.dumps(recipe, sort_keys=True, default=str).encode()).hexdigest()
        return dict(mode=self.mode, fingerprint=fingerprint, replicas=self._data_layout()[0],
                    sp=self.parallel_cfg.sp_size, cp=self.parallel_cfg.cp_size,
                    accumulation=getattr(self.trainer, "accumulate_grad_batches", 1))

    def load_state_dict(self, state_dict):
        # Older H5 checkpoints only contain the dataloader cursor.
        if state_dict and state_dict != self.state_dict():
            raise ValueError("Data mode, H5 recipe, parallel layout or accumulation changed")

    def _selected(self, entries):
        if not self.include:
            return [e for e in entries if e.get("enabled", True)]
        return [e for e in entries if e["name"] in self.include or e.get("id") in self.include]

    def setup(self, stage: Optional[str] = None) -> None:
        if self.mode == "packed_plan":
            from wm_common.data.packed import PackedPlan
            if not self.packed_run or self.include:
                raise ValueError("Set data.packed_run and select sources when compiling the plan")
            if self.train_dataset is None:
                self.train_dataset = PackedPlan(self.packed_run, *self._data_layout(),
                                                normalize=self.normalize_scene, network=self.network)
            return

        if self.mode == "synthetic":
            if self.train_dataset is None:
                self.train_dataset = SyntheticMultiViewDataset(**self.synthetic_cfg)
            if self.val_dataset is None:
                val_cfg = dict(self.synthetic_cfg)
                val_cfg["num_samples"] = min(int(val_cfg.get("num_samples", 16)), 8)
                val_cfg["seed"] = int(val_cfg.get("seed", 42)) + 10000
                self.val_dataset = SyntheticMultiViewDataset(**val_cfg)
            return

        if self.mode == "h5":
            from wm_common.data.native import build_mixture
            from worldmirror3.datasets.loaders import build_dataset

            if stage in (None, "fit") and self.train_dataset is None:
                entries = self.train_entries + self.single_entries
                unknown = self.include - {e["name"] for e in entries} - {e.get("id") for e in entries}
                if unknown:
                    raise ValueError(f"Unknown data.include entries: {sorted(unknown)}")
                self.multi_dataset = build_mixture(build_dataset, self._selected(self.train_entries), self.defaults)
                self.single_dataset = build_mixture(build_dataset, self._selected(self.single_entries), self.defaults)
                if self.multi_dataset is not None and self.single_dataset is not None:
                    self.train_dataset = self.multi_dataset + self.single_dataset
                else:
                    self.train_dataset = self.multi_dataset or self.single_dataset
                if self.train_dataset is None:
                    raise ValueError("No training datasets selected")
            if stage in (None, "fit", "validate") and self.val_entries and self.val_dataset is None:
                defaults = dict(self.defaults, split="val", aug_crop=False, seq_aug_crop=0, augmentation=None)
                self.val_dataset = build_mixture(build_dataset, self.val_entries, defaults)
            return

        raise ValueError(f"Unsupported data mode: {self.mode!r}; expected 'h5', 'packed_plan' or 'synthetic'.")

    def _data_layout(self):
        return self.parallel_cfg.data_layout(
            getattr(self.trainer, "world_size", 1), getattr(self.trainer, "global_rank", 0)
        )

    def _distributed_sampler(self, dataset, shuffle):
        if dataset is None:
            return None
        replicas, rank = self._data_layout()
        return DistributedSampler(dataset, num_replicas=replicas, rank=rank, shuffle=shuffle)

    def _loader_kwargs(self):
        return dict(
            num_workers=self.num_workers,
            prefetch_factor=self.prefetch_factor if self.num_workers else None,
            persistent_workers=self.num_workers > 0,
            pin_memory=self.pin_memory,
            collate_fn=partial(collate_multiview_views, normalize_scene=self.normalize_scene),
            worker_init_fn=_default_worker_init_fn,
            generator=torch.Generator().manual_seed(self.seed + self._data_layout()[1]),
        )

    def train_dataloader(self) -> DataLoader:
        assert self.train_dataset is not None
        if self.mode == "packed_plan":
            kwargs = self._loader_kwargs()
            kwargs.pop("collate_fn")
            from wm_common.data.training import PackedLoader, PlanIdentity

            ds = self.train_dataset
            identity = PlanIdentity(
                ds.fingerprint, len(ds), ds.replicas, getattr(self.trainer, "world_size", 1),
                sp=self.parallel_cfg.sp_size, cp=self.parallel_cfg.cp_size,
                accumulation=getattr(self.trainer, "accumulate_grad_batches", 1),
                scale_frames=ds.scale_frames,
            )
            if self.trainer.max_steps > math.ceil(len(ds) / identity.accumulation):
                raise ValueError("trainer.max_steps exceeds the available packed plan")
            return PackedLoader(ds, identity=identity, require_resume=self.require_packed_resume,
                                restored_steps=self.trainer.global_step if self.require_packed_resume else None,
                                **kwargs)
        if self.mode == "h5":
            from wm_common.data.native import native_loader

            return native_loader(self.multi_dataset, self.single_dataset, dataset=self.train_dataset,
                                 layout=self._data_layout(),
                                 defaults=self.defaults, sampler=self.sampler_cfg, **self._loader_kwargs())
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            sampler=self._distributed_sampler(self.train_dataset, shuffle=True),
            **self._loader_kwargs(),
        )

    def val_dataloader(self):
        if self.val_dataset is None:
            return []
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            sampler=self._distributed_sampler(self.val_dataset, shuffle=False),
            **self._loader_kwargs(),
        )
