"""Expose shared packed batches with model-specific normalization and dataset labels."""
from pathlib import Path

from wm_common.data.config import PRESETS
from wm_common.data.training import PackedBatches


class PackedPlan(PackedBatches):
    def __init__(self, run, replicas, rank, normalize=True, *, network="worldmirror3"):
        self.network = network
        from wm_common.data.sampler.config import load_config
        from wm_common.data.sampler.replay import read_plan
        from wm_common.data.reader import H5Reader

        run = Path(run)
        config = load_config(run / "config.yaml")
        if "sampler" not in config or config["data_parallel_world_size"] != replicas:
            raise ValueError("Use a public plan matching the number of data replicas")
        plan = read_plan(run / "plan", config)
        self.fingerprint = config["plan_fingerprint"]
        super().__init__(plan, replicas=replicas, rank=rank, reader=H5Reader(run / "data", config),
                         scale_frames=PRESETS[network].scale.frames if normalize else None)

    def __getitem__(self, index):
        batch = super().__getitem__(index)
        if self.network == "worldmirror3":
            batch["dataset"] = batch["dataset"][0]
        return batch
