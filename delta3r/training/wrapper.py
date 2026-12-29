"""Delta3R supervised Lightning module for shared packed-plan runs."""
import math
from pathlib import Path

import lightning as L
import torch
from safetensors.torch import load_file

from delta3r.weights import download_training_checkpoint
from wm_common.training.optim import _unwrapped_name, clip_grad_norm

from .losses import Delta3RLoss
from .model import Delta3RTraining


class DeltaTrainModule(L.LightningModule):
    def __init__(self, *, pretrained, parallel_cfg, loss_cfg, optimizer_cfg, scheduler_cfg,
                 seed, lr_scale, fsdp):
        super().__init__()
        self.parallel_cfg = parallel_cfg
        self.parallel = None
        self.seed = seed
        self.model = Delta3RTraining()
        if pretrained:
            path = (download_training_checkpoint()
                    if pretrained == "hf" else Path(pretrained).expanduser())
            if path.suffix == ".safetensors":
                state = load_file(str(path))
            else:
                state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
                state = state.get("state_dict", state)
            weights = {k.removeprefix("model."): v for k, v in state.items()}
            if not any(k.startswith("depth_head_aux.") for k in weights):
                self.print("Initializing missing training probes from the recipe seed")
                weights.update(self.model.depth_head_aux.state_dict(prefix="depth_head_aux."))
            self.model.load_state_dict(weights, strict=True)
        if not fsdp:
            self.model.checkpoint_blocks()
        loss = dict(loss_cfg)
        weights = [loss.pop("camera_weight"), loss.pop("depth_weight")]
        weights.extend([loss.pop("aux_depth_weight")] * len(self.model.layers))
        if not all(0 <= weight < float("inf") for weight in weights):
            raise ValueError("Loss weights must be nonnegative and finite")
        loss["weights"] = weights
        self.criterion = Delta3RLoss(self.model.layers, **loss)
        self.schedule = dict(initial_lrs=[lr_scale * lr for lr in optimizer_cfg["initial_lrs"]],
                             max_steps=int(scheduler_cfg["max_steps"]))
        self.max_norm = optimizer_cfg["max_grad_norm"]
        if self.schedule["max_steps"] < 1 or not 0 < self.max_norm < float("inf"):
            raise ValueError("Expected positive scheduler.max_steps and optimizer.max_grad_norm")
        lrs = self.schedule["initial_lrs"]
        if len(lrs) != 4 or not all(0 <= lr < float("inf") for lr in lrs):
            raise ValueError("Expected four nonnegative finite learning rates")

    def setup(self, stage=None):
        if self.parallel is None:
            self.parallel = self.parallel_cfg.initialize(16)

    def on_after_batch_transfer(self, batch, dataloader_idx):
        return self.parallel.sync_batch(batch) if self.parallel else batch

    def training_step(self, batch, batch_idx):
        dp, rank = self.parallel_cfg.data_layout(self.trainer.world_size, self.global_rank)
        torch.manual_seed(self.seed + batch_idx * dp + rank)
        predictions = self.model(batch["img"], parallel=self.parallel)
        loss, terms = self.criterion(batch, predictions)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {self.global_step}")
        self.log("train/loss", loss, prog_bar=True, on_step=True, on_epoch=False)
        for name, value in zip(("camera", "depth", "l16", "l20"), terms, strict=True):
            self.log(f"train/loss_{name}", value, on_step=True, on_epoch=False)
        return loss

    def on_before_optimizer_step(self, optimizer):
        norm = clip_grad_norm(self, self.trainer.strategy.model, self.max_norm)
        if not torch.isfinite(norm):
            raise FloatingPointError(f"Non-finite gradient norm at step {self.global_step}")
        self.log("train/grad_norm", norm, on_step=True, on_epoch=False)

    def configure_optimizers(self):
        # Group order is part of the Lightning optimizer checkpoint format.
        groups = [dict(params=[], lr=lr, weight_decay=wd) for lr, wd in
                  zip(self.schedule["initial_lrs"], (0.2, 0.2, 0., 0.2), strict=True)]
        for name, param in self.model.named_parameters():
            name = _unwrapped_name(name)
            if name.startswith("visual_geometry_transformer.aggregator.patch_embed."):
                index = 0
            elif name.startswith("cam_head."):
                index = 3
            elif name.endswith((".fda.A_log", ".fda.dt_bias")):
                index = 2
            else:
                index = 1
            groups[index]["params"].append(param)
        optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.95))
        total = self.schedule["max_steps"]

        def cosine(step):
            # Delta3R starts at full LR, then schedules the next update at step + 1.
            position = min(step + 1, total) if step else 0
            return 0.6 + 0.4 * math.cos(math.pi * position / total)

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, cosine)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}
