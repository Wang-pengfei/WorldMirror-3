"""Read public sampling plans independently of model and optimizer settings."""
import hashlib
import json

import yaml

from .settings import sampling_config


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def plan_settings(raw):
    """Accept old public trainer YAML as input, always write plan + data."""
    if not isinstance(raw, dict) or raw.keys() - {"plan", "data", "trainer"}:
        raise ValueError("Expected a public sampling config with plan and data")
    if "trainer" in raw:
        trainer = raw["trainer"]
        keys = {"max_steps": "steps", "seed": "seed", "data_parallel_world_size": "replicas"}
        if ("plan" in raw or not isinstance(trainer, dict)
                or trainer.keys() - keys.keys() - {"recipe", "lr_scale", "aux_depth_weight"}
                or trainer.get("recipe", "resume") != "resume"):
            raise ValueError("Use plan.steps, plan.seed and plan.replicas for sampling")
        return {new: trainer[old] for old, new in keys.items() if old in trainer}
    plan = raw.get("plan", {})
    if not isinstance(plan, dict) or plan.keys() - {"steps", "seed", "replicas"}:
        raise ValueError("Use only plan.steps, plan.seed and plan.replicas for sampling")
    return plan


def load_config(path):
    raw = yaml.safe_load(path.read_text())
    plan = plan_settings(raw)
    if "trainer" in raw:
        plan.setdefault("replicas", 1)
    return sampling_config(plan, raw.get("data"))
