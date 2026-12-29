"""Lightning binds the local GPU and initializes the world before callback setup."""
from dataclasses import replace
import json
from pathlib import Path
import warnings

import lightning as L
import torch

from wm_common.acceleration.backend import bind, negotiate, release


class Acceleration(L.Callback):
    def __init__(self, cfg):
        self.network = cfg.get("network", "worldmirror3")
        self.mode = cfg.get("acceleration", {}).get("backend", "auto")
        self.output = Path(cfg.output_dir).expanduser()
        self.precision = str(cfg.trainer.get("precision", "32-true"))
        self.head_dim = cfg.model.get("embed_dim", 1024) // cfg.model.get("num_heads", 16)

    def setup(self, trainer, pl_module, stage):
        device = trainer.strategy.root_device
        parallel = pl_module.parallel_cfg
        dataset = trainer.datamodule.train_dataset
        plan = getattr(dataset, "plan", None)
        short_plan = plan is not None and int(plan[0]["n"].max()) <= 64
        selected = negotiate(device, self.network, self.mode, parallel, short_plan=short_plan,
                             compatible=self.head_dim == 64 and self.precision in
                             ("32-true", "bf16-mixed", "16-mixed", "bf16-true", "16-true"))
        self.token = bind(device, selected)
        pl_module.parallel_cfg = replace(parallel, cp_backend=selected.cp_backend)
        cp = selected.cp_backend if parallel.cp_size > 1 else "off"
        self.actual = dict(backend=selected.backend, cp_backend=cp)
        if not trainer.is_global_zero:
            return
        gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
        dp = trainer.world_size // parallel.size
        native = selected.backend == "native"
        details = {
            "Model": "Delta3R" if self.network == "delta3r" else "WorldMirror 3",
            "GPU": gpu,
            "Attention": {"native": "FlashAttention-3", "torch": "PyTorch SDPA",
                          "fa2": "FlashAttention-2"}[selected.backend],
            "Context Parallel": {"off": "Off", "torch": "PyTorch KV gather", "magi": "MagiAttention"}[cp],
            "Parallelism": f"DP={dp} SP={parallel.sp_size} CP={parallel.cp_size}",
            "Precision": self.precision,
        }
        if self.network == "delta3r":
            details["Causal Attention"] = "MagiAttention" if native or cp == "magi" else "Frame-wise"
            details["FDA"] = "Triton" if native else "PyTorch"
            if self.precision == "32-true":
                details["Precision"] = "FP32 with BF16 autocast"
        print("\n".join(f"{name:20}{value}" for name, value in details.items()), flush=True)
        (self.output / "acceleration.json").write_text(json.dumps({**self.actual, **details}, indent=2) + "\n")

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        checkpoint["acceleration"] = self.actual

    def on_load_checkpoint(self, trainer, pl_module, checkpoint):
        previous = checkpoint.get("acceleration")
        if previous and previous != self.actual:
            raise ValueError(f"Resolved acceleration changed from {previous} to {self.actual}. "
                             "Restore the previous backends or use train.pretrained for a new run.")
        if not previous and trainer.is_global_zero:
            warnings.warn("Legacy checkpoint has no acceleration metadata. Exact numerical replay is unverified.")

    def on_exception(self, trainer, pl_module, exception):
        self.teardown(trainer, pl_module, None)

    def teardown(self, trainer, pl_module, stage):
        if hasattr(self, "token"):
            release(self.token)
            del self.token
