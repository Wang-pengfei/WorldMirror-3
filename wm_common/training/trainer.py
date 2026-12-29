"""Shared Lightning runtime. Model recipes own their numerical settings."""
import os
import warnings
from pathlib import Path

os.environ.setdefault("LITMODELS_HIDE_TIP", "1")

import lightning as L
import torch
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.strategies import DDPStrategy, FSDPStrategy
from omegaconf import DictConfig, OmegaConf
from torch.distributed.fsdp import MixedPrecision

from wm_common.training.acceleration import Acceleration
from wm_common.training.datamodule import WorldMirrorDataModule
from wm_common.training.parallel import ParallelConfig


class TrainingRecipe(L.Callback):
    """A full restart restores moments and clocks for exactly this training recipe."""
    def __init__(self, cfg):
        self.native_h5 = cfg.network == "worldmirror3" and cfg.data.mode == "h5"
        self.recipe = {key: OmegaConf.to_container(cfg[key], resolve=True)
                       for key in ("model", "loss", "optimizer", "scheduler", "parallel")}
        self.recipe["deterministic"] = cfg.trainer.get("deterministic") or False
        self.recipe.update(network=cfg.network, seed=cfg.seed, precision=cfg.trainer.precision,
                           accumulation=cfg.trainer.accumulate_grad_batches,
                           serial_replace_switch_step=cfg.train.get("serial_replace_switch_step"),
                           conditioning=cfg.train.get("cond_sampling_probs", None))
        if self.recipe["conditioning"] is not None:
            self.recipe["conditioning"] = list(self.recipe["conditioning"])

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        checkpoint["training_recipe"] = self.recipe

    def on_load_checkpoint(self, trainer, pl_module, checkpoint):
        # The standalone H5 launcher saved the data layout but no training recipe.
        if (self.native_h5 and "training_recipe" not in checkpoint
                and checkpoint.get("WorldMirrorDataModule", {}).get("mode") == "h5"):
            if trainer.is_global_zero:
                warnings.warn("Legacy WM3 H5 checkpoint has no training recipe. Check optimizer and scheduler settings.")
            return
        saved = {"deterministic": False, **checkpoint.get("training_recipe", {})}
        if "parallel" in saved:
            # Older Delta3R recipes omitted the default Magi chunk. Compare resolved CP.
            parallel = dict(saved["parallel"])
            requested = self.recipe["parallel"].copy()
            for item in (parallel, requested):
                item.setdefault("magi_chunk_size", 512)
            if "acceleration" in checkpoint or requested["cp_backend"] == "auto":
                parallel["cp_backend"] = requested["cp_backend"]
            if parallel == requested:
                saved = {**saved, "parallel": self.recipe["parallel"]}
        changed = sorted(k for k in self.recipe if saved.get(k) != self.recipe[k])
        if changed:
            raise ValueError(f"Training recipe changed: {changed}. Use train.pretrained for a new run.")


def _build_strategy(strategy_cfg: DictConfig, trainer_cfg: dict, network="worldmirror3"):
    kind = str(strategy_cfg.get("type", "auto"))
    if kind == "auto":
        devices = trainer_cfg.get("devices", "auto")
        single_device = devices == 1 or (isinstance(devices, list) and len(devices) == 1)
        if single_device and trainer_cfg.get("num_nodes", 1) == 1:
            return "auto"
        # Lightning's automatic multi-device DDP does not discover unused parameters.
        kind = "ddp"
    if kind == "ddp":
        # The prior encoders and learned null tokens are mutually exclusive per step.
        return DDPStrategy(find_unused_parameters=bool(strategy_cfg.get("find_unused_parameters", True)))
    if kind == "fsdp":
        if network == "delta3r":
            from torch.distributed.fsdp.wrap import ModuleWrapPolicy
            from delta3r.models.layers.dinov3 import DinoV3SelfAttentionBlock
            # Do not wrap DPT: its chunked training path calls _forward_impl directly.
            wrap = ModuleWrapPolicy({DinoV3SelfAttentionBlock})
            activation = wrap
        else:
            from worldmirror3.training.fsdp import worldmirror_wrap_policy, worldmirror_activation_checkpointing_policy
            wrap = worldmirror_wrap_policy()
            activation = worldmirror_activation_checkpointing_policy()
        return FSDPStrategy(
            sharding_strategy=str(strategy_cfg.get("sharding_strategy", "FULL_SHARD")),
            use_orig_params=True,
            state_dict_type="full",
            auto_wrap_policy=wrap,
            activation_checkpointing_policy=activation,
            mixed_precision=MixedPrecision(
                param_dtype=torch.float32,
                reduce_dtype=torch.float32,
                buffer_dtype=torch.float32,
            ),
            limit_all_gathers=True,
        )
    raise ValueError(f"Unknown strategy type: {kind!r}")


def fit(cfg: DictConfig, *, extra_callbacks=()) -> None:
    network = cfg.get("network", "worldmirror3")
    if network not in ("worldmirror3", "delta3r"):
        raise ValueError(f"Unknown model: {network}")
    if cfg.train.get("resume") and cfg.train.get("pretrained") == "hf":
        cfg.train.pretrained = None
    # Set these before seeding, CUDA discovery or importing native attention.
    deterministic = cfg.trainer.get("deterministic")
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        os.environ["MAGI_ATTENTION_DETERMINISTIC_MODE"] = "1"
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    L.seed_everything(int(cfg.seed), workers=True)
    torch.set_float32_matmul_precision("high")
    if cfg.train.get("pretrained") and cfg.train.get("resume"):
        raise ValueError("Choose either train.pretrained for initialization or train.resume for a full restart.")

    output_dir = Path(cfg.output_dir).expanduser().resolve()
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model_cfg = OmegaConf.to_container(cfg.model, resolve=True)
    loss_cfg = OmegaConf.to_container(cfg.loss, resolve=True)
    optimizer_cfg = OmegaConf.to_container(cfg.optimizer, resolve=True)
    scheduler_cfg = OmegaConf.to_container(cfg.scheduler, resolve=True)
    data_cfg = OmegaConf.to_container(cfg.data, resolve=True)
    parallel_cfg = ParallelConfig(**cfg.parallel)

    scale = float(optimizer_cfg.pop("lr_scale", 1.0))
    if not 0 < scale < float("inf"):
        raise ValueError("optimizer.lr_scale must be positive and finite")
    if network == "delta3r":
        from delta3r.training.wrapper import DeltaTrainModule
        if data_cfg["mode"] != "packed_plan":
            raise ValueError("Delta3R requires data.mode=packed_plan")
        if model_cfg["num_heads"] != 16:
            raise ValueError("Delta3R requires 16 attention heads")
        module = DeltaTrainModule(
            pretrained=cfg.train.get("pretrained"), parallel_cfg=parallel_cfg,
            loss_cfg=loss_cfg, optimizer_cfg=optimizer_cfg, scheduler_cfg=scheduler_cfg,
            seed=cfg.seed, lr_scale=scale, fsdp=cfg.strategy.type == "fsdp",
        )
    else:
        from worldmirror3.training.wrapper import WorldMirrorTrainModule
        for key in ("lr", "pretrained_lr", "head_lr"):
            if key in optimizer_cfg:
                optimizer_cfg[key] *= scale
        module = WorldMirrorTrainModule(
            model_cfg=model_cfg,
            loss_cfg=loss_cfg,
            optimizer_cfg=optimizer_cfg,
            scheduler_cfg=scheduler_cfg,
            pretrained=cfg.train.get("pretrained"),
            cond_sampling_probs=cfg.train.get("cond_sampling_probs", [0.0, 0.0, 0.0]),
            serial_replace_switch_step=int(cfg.train.get("serial_replace_switch_step", -1)),
            parallel_cfg=parallel_cfg,
        )
    datamodule = WorldMirrorDataModule(
        **data_cfg, network=network, parallel_cfg=parallel_cfg, require_packed_resume=bool(cfg.train.get("resume"))
    )

    callbacks = [Acceleration(cfg), *extra_callbacks, LearningRateMonitor(logging_interval="step")]
    if cfg.trainer.get("enable_checkpointing", True):
        callbacks.append(ModelCheckpoint(
            dirpath=str(ckpt_dir),
            filename="step={step}",
            every_n_train_steps=int(cfg.train.get("save_every_n_steps", 2500)),
            save_top_k=-1,
            save_last="link",
            save_weights_only=bool(cfg.train.get("save_weights_only", False)),
            auto_insert_metric_name=False,
        ))
    if "network" in cfg:
        callbacks.append(TrainingRecipe(cfg))
    loggers = [CSVLogger(save_dir=str(output_dir), name="csv")]

    trainer_cfg = OmegaConf.to_container(cfg.trainer, resolve=True)
    if trainer_cfg.get("gradient_clip_val"):
        raise ValueError("Set optimizer.max_grad_norm instead of trainer.gradient_clip_val for sharded clipping.")
    if data_cfg.get("mode") == "packed_plan":
        trainer_cfg.update(max_epochs=1, limit_val_batches=0)
    elif data_cfg.get("mode") == "h5" and not data_cfg.get("val_datasets"):
        trainer_cfg.setdefault("limit_val_batches", 0)
    strategy = _build_strategy(cfg.strategy, trainer_cfg, network)
    trainer = L.Trainer(
        default_root_dir=str(output_dir),
        strategy=strategy,
        use_distributed_sampler=False,  # The data module shards indices, not dynamic batches.
        callbacks=callbacks,
        logger=loggers,
        **trainer_cfg,
    )
    # Pin SDPA fallbacks only. Explicit flash and FDA kernels have their own
    # deterministic backward paths and avoid quadratic attention workspaces.
    from contextlib import nullcontext
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel(SDPBackend.MATH) if deterministic else nullcontext():
        trainer.fit(
            model=module,
            datamodule=datamodule,
            ckpt_path=cfg.train.get("resume"),
        )
