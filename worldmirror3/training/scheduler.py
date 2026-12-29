"""Linear-warmup + cosine-annealing learning-rate scheduler for multi-group AdamW."""
from __future__ import annotations

import math
import torch


class WarmupCosineAnnealingLR(torch.optim.lr_scheduler.LRScheduler):
    """Per-step linear warmup followed by cosine decay down to ``eta_min_ratio * base_lr``."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        max_steps: int,
        warmup_steps: int = 5000,
        eta_min_ratio: float = 0.1,
        last_epoch: int = -1,
    ) -> None:
        self.max_steps = max(int(max_steps), 1)
        self.warmup_steps = max(int(warmup_steps), 0)
        self.eta_min_ratio = float(eta_min_ratio)
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self):
        # LRScheduler calls step() once at construction. The reference optimizer
        # makes the first update at base LR and only then advances the warmup.
        if self.last_epoch == 0:
            return self.base_lrs
        step = self.last_epoch + 1
        if self.warmup_steps > 0 and step <= self.warmup_steps:
            return [lr * step / self.warmup_steps for lr in self.base_lrs]
        floors = [lr * self.eta_min_ratio for lr in self.base_lrs]
        if step >= self.max_steps:
            return floors
        angle = math.pi * (step - self.warmup_steps) / (self.max_steps - self.warmup_steps)
        return [lo + (lr - lo) * (1 + math.cos(angle)) / 2 for lr, lo in zip(self.base_lrs, floors)]
