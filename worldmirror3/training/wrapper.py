"""Slim LightningModule for supervised WorldMirror 3 training.

Shares the exact ``WorldMirror`` model class and ``configs/model.yaml`` schema
with inference (``worldmirror3/pipeline.py``) so variable names and checkpoint
``state_dict`` keys are 100% identical across training and inference.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from lightning import LightningModule
from safetensors.torch import load_file as load_safetensors
from wm_common.training.optim import clip_grad_norm, _unwrapped_name

from worldmirror3.models.worldmirror import WorldMirror
from worldmirror3.runtime.weights import download_checkpoint
from worldmirror3.training.losses import SupervisedLoss
from wm_common.training.parallel import ParallelConfig
from worldmirror3.training.scheduler import WarmupCosineAnnealingLR


_NO_DECAY = (
    "cls_token", "storage_tokens", "register_tokens", "register_token", "camera_token",
    "extr_token", "intr_token", "pose_cond_null_token", "intr_cond_null_token",
    "pos_embed", "mask_token",
)


def _load_state_dict(path: str | Path) -> Dict[str, torch.Tensor]:
    # Hub snapshot links retain the file format; the target blob has no suffix.
    p = download_checkpoint("train.pretrained") if path == "hf" else Path(path).expanduser().absolute()
    if p.suffix.lower() == ".safetensors" or p.resolve().suffix.lower() == ".safetensors":
        state = load_safetensors(str(p), device="cpu")
    else:
        data = torch.load(str(p), map_location="cpu", weights_only=True)
        state = data.get("state_dict", data)
    if any(k.startswith("model.") for k in state):
        state = {k[6:]: v for k, v in state.items() if k.startswith("model.")}
    return state


class WorldMirrorTrainModule(LightningModule):
    """Single-stage supervised LightningModule for WorldMirror 3."""

    def __init__(
        self,
        model_cfg: Dict[str, Any],
        loss_cfg: Optional[Dict[str, Any]] = None,
        optimizer_cfg: Optional[Dict[str, Any]] = None,
        scheduler_cfg: Optional[Dict[str, Any]] = None,
        pretrained: Optional[str] = None,
        cond_sampling_probs: Sequence[float] = (0.0, 0.0, 0.0),
        serial_replace_switch_step: int = -1,
        parallel_cfg: Optional[ParallelConfig] = None,
    ) -> None:
        super().__init__()
        self.parallel_cfg = parallel_cfg or ParallelConfig()
        self.parallel = None
        self.model_cfg = dict(model_cfg)
        self.loss_cfg = dict(loss_cfg or {})
        self.optimizer_cfg = dict(optimizer_cfg or {})
        self.scheduler_cfg = dict(scheduler_cfg or {})
        self.pretrained = pretrained
        self.cond_sampling_probs = [float(p) for p in cond_sampling_probs]
        if len(self.cond_sampling_probs) != 3 or not all(0 <= p <= 1 for p in self.cond_sampling_probs):
            raise ValueError("cond_sampling_probs must contain three probabilities [pose, depth, intr]")
        self.serial_replace_switch_step = int(serial_replace_switch_step)

        self.model = WorldMirror(**self.model_cfg)
        self.criterion = SupervisedLoss(**self.loss_cfg)

        if self.pretrained:
            self._load_pretrained(self.pretrained)

        # Save the original dimensionality before FSDP turns even matrices into 1D shards.
        self._no_decay = {
            name: p.ndim < 2 or any(token in name for token in _NO_DECAY)
            for name, p in self.model.named_parameters()
        }
        if self.serial_replace_switch_step >= 0 and self.model.enable_serial_attn:
            self._set_serial_active(self.serial_replace_switch_step == 0)

    def setup(self, stage=None):
        # Lightning has initialized DDP/FSDP's default group at this point.
        if self.parallel is None:
            self.parallel = self.parallel_cfg.initialize(self.model_cfg.get("num_heads", 16))

    def on_after_batch_transfer(self, batch, dataloader_idx):
        return self.parallel.sync_batch(batch) if self.parallel is not None else batch

    def _load_pretrained(self, path: str) -> None:
        state = _load_state_dict(path)
        expected = self.model.state_dict()
        matched = {k: v for k, v in state.items() if k in expected and expected[k].shape == v.shape}
        if not any(name in matched for name, _ in self.model.named_parameters()):
            raise ValueError("The initialization checkpoint contains no compatible model parameters.")
        missing = sorted(set(expected) - set(matched))
        unexpected = sorted(set(state) - set(matched))
        self.model.load_state_dict(matched, strict=False)
        print(
            f"[WorldMirrorTrainModule] Loaded {len(matched)}/{len(expected)} tensors from {path} "
            f"(missing={len(missing)}, ignored={len(unexpected)})"
        )

    def _set_serial_active(self, active: bool) -> None:
        self.model.serial_replaces_inter_frame = bool(active)
        self.model.visual_geometry_transformer.aggregator.serial_replaces_inter_frame = bool(active)

    def _maybe_switch_serial_mode(self) -> None:
        if self.serial_replace_switch_step <= 0 or not self.model.enable_serial_attn:
            return
        should_be_active = self.global_step >= self.serial_replace_switch_step
        agg = self.model.visual_geometry_transformer.aggregator
        if agg.serial_replaces_inter_frame != should_be_active:
            self._set_serial_active(should_be_active)
            print(f"[WorldMirrorTrainModule] step={self.global_step}: serial_replaces_inter_frame -> {should_be_active}")

    def _sample_cond_flags(self, batch: Dict[str, Any]) -> List[int]:
        """Match the same optimizer-step draw across ranks and checkpoint restarts."""
        rng = np.random.default_rng(int(self.global_step))
        keys = ("camera_poses", "depthmap", "camera_intrs")
        return [int(rng.random() < p and key in batch) for p, key in zip(self.cond_sampling_probs, keys)]

    def forward(self, batch: Dict[str, Any], cond_flags: Optional[Sequence[int]] = None, is_inference: bool = False):
        if self.parallel_cfg.size > 1 and self.parallel is None:
            raise RuntimeError("Call setup() after initializing distributed training to enable SP/CP")
        return self.model(views=batch, cond_flags=cond_flags, is_inference=is_inference, parallel=self.parallel)

    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        self._maybe_switch_serial_mode()
        preds = self.forward(batch, cond_flags=self._sample_cond_flags(batch))
        loss, logs = self.criterion(preds, batch)

        self.log("train/loss", loss, prog_bar=True, on_step=True, sync_dist=False)
        for name, val in logs.items():
            self.log(f"train/{name}", val, prog_bar=(name in ("loss_cam", "loss_depth")), on_step=True, sync_dist=False)
        return loss

    @torch.no_grad()
    def validation_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        self._maybe_switch_serial_mode()
        preds = self.forward(batch, cond_flags=[0, 0, 0])
        loss, logs = self.criterion(preds, batch)
        size = batch["img"].shape[0]
        self.log("val/loss", loss, prog_bar=True, on_epoch=True, sync_dist=True, batch_size=size)
        self.log_dict({f"val/{k}": v for k, v in logs.items()}, on_epoch=True, sync_dist=True, batch_size=size)
        return loss

    def on_before_optimizer_step(self, optimizer: torch.optim.Optimizer) -> None:
        # Lightning has unscaled gradients and finished accumulation at this point.
        norm = clip_grad_norm(self, self.trainer.strategy.model, float(self.optimizer_cfg.get("max_grad_norm", 0.5)))
        if not torch.isfinite(norm):
            raise FloatingPointError(f"Non-finite gradient norm at step {self.global_step}")
        self.log("train/grad_norm", norm, on_step=True, on_epoch=False)

    def _build_param_groups(self):
        opt = self.optimizer_cfg
        base_lr = float(opt.get("lr", 1e-5))
        lrs = {
            "pretrained": float(opt.get("pretrained_lr", 5e-6)),
            "backbone": base_lr,
            "new": float(opt.get("head_lr", base_lr)),
        }
        weight_decay = float(opt.get("weight_decay", 0.02))
        pretrained_prefixes = tuple(opt.get(
            "pretrained_prefixes",
            ("visual_geometry_transformer.aggregator.patch_embed", "cam_head."),
        ))
        head_prefixes = tuple(opt.get("head_prefixes", ("depth_head", "depth_head_aux")))
        buckets = {(role, no_decay): [] for role in lrs for no_decay in (False, True)}
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            name = _unwrapped_name(name)
            if any(key in name for key in head_prefixes):
                role = "new"
            elif any(key in name for key in pretrained_prefixes):
                role = "pretrained"
            else:
                role = "backbone"
            buckets[role, self._no_decay[name]].append(param)

        return [
            {"name": f"{role}_{'no_decay' if no_decay else 'decay'}", "params": params,
             "lr": lrs[role], "weight_decay": 0.0 if no_decay else weight_decay}
            for (role, no_decay), params in buckets.items() if params
        ]

    def configure_optimizers(self):
        opt = self.optimizer_cfg
        fused = bool(opt.get("fused", True)) and self.device.type == "cuda"
        optimizer = torch.optim.AdamW(
            self._build_param_groups(),
            betas=tuple(float(b) for b in opt.get("betas", (0.9, 0.95))),
            eps=float(opt.get("eps", 1e-8)),
            fused=fused,
            foreach=bool(opt.get("foreach", False)) and not fused,
        )

        sched_cfg = self.scheduler_cfg
        max_steps = int(sched_cfg.get("max_steps", getattr(self._trainer, "max_steps", 150000)))
        warmup_steps = int(sched_cfg.get("warmup_steps", 5000))
        eta_min_ratio = float(sched_cfg.get("eta_min_ratio", 0.1))
        scheduler = WarmupCosineAnnealingLR(
            optimizer,
            max_steps=max_steps,
            warmup_steps=warmup_steps,
            eta_min_ratio=eta_min_ratio,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step", "frequency": 1},
        }
