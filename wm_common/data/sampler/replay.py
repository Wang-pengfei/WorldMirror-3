"""Read immutable public RGB-D plans, including historical v1 fingerprints."""
import json
from pathlib import Path

import yaml

from .plan import read_public


def _v1_recipe(config, path):
    """Only v1 hashed the full training recipe, including its loss and LR."""
    recipe = {k: v for k, v in config.items() if k not in ("plan_fingerprint", "index_digests")}
    trainer = yaml.safe_load(path.read_text()).get("trainer")
    if trainer is None:
        return recipe
    defaults = Path(__file__).parents[2] / "configs/model/delta3r.yaml"
    model = yaml.safe_load(defaults.read_text())
    loss = model["loss"]
    aux = trainer.get("aux_depth_weight", loss.pop("aux_depth_weight"))
    loss["weights"] = [loss.pop("camera_weight"), loss.pop("depth_weight"), aux, aux]
    lrs = model["optimizer"]["initial_lrs"]
    if trainer.get("recipe") == "resume":
        recipe["recipe"] = "resume"
        lrs = [1.75e-6, 1.75e-5, 1.75e-5, 3.5e-5]
    scale = trainer.get("lr_scale", 1.0)
    return dict(recipe, loss=loss, initial_lrs=[lr * scale for lr in lrs],
                clip_grad_norm=model["optimizer"]["max_grad_norm"])


def read_plan(directory, config, *, config_path=None):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("version") == "public-rgbd-v1":
        recipe = _v1_recipe(config, config_path or directory.parent / "config.yaml")
        steps, samples = read_public(directory, recipe, manifest)
        config.update(plan_fingerprint=recipe["plan_fingerprint"], index_digests=recipe["index_digests"])
        return steps, samples
    return read_public(directory, config, manifest)
