"""Validate public planning inputs independently of the historical recipes."""

import math

from .balance import PATCH


def positive(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def sampling_config(plan, data):
    if set(plan) != {"steps", "seed", "replicas"}:
        raise ValueError("Expected plan.steps, plan.seed and plan.replicas")
    if not isinstance(data, dict) or set(data) != {"datasets", "sampler"}:
        raise ValueError("Expected data.datasets and data.sampler")
    dp = plan["replicas"]
    if (
        any(type(i) is not int or i < 1 for i in (dp, plan["steps"]))
        or type(plan["seed"]) is not int
        or not 0 <= plan["seed"] < 2**31
    ):
        raise ValueError("Invalid steps, seed or DP size")
    weights = data["datasets"]

    if not isinstance(weights, dict) or not weights or not all(positive(x) for x in weights.values()):
        raise ValueError("Provide positive finite dataset weights")
    s = data["sampler"]
    required = {"frames", "pixels", "max_tokens_per_dp", "min_crop_retention", "max_repeat_fraction"}
    if not isinstance(s, dict) or not required <= s.keys() <= required | {"max_batch_frames", "matrixcity_max_repeat_fraction"}:
        raise ValueError("Unexpected sampler settings")
    for name, minimum in (("frames", 2), ("pixels", PATCH**2)):
        pair = s[name]
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not all(type(x) is int for x in pair)
            or not minimum <= pair[0] <= pair[1]
        ):
            raise ValueError(f"Invalid {name} range")
    if (
        not positive(s["min_crop_retention"])
        or s["min_crop_retention"] > 1
        or type(s["max_repeat_fraction"]) not in (int, float)
        or not 0 <= s["max_repeat_fraction"] < 1
    ):
        raise ValueError("Invalid crop or repeat fraction")
    revisit = s.get("matrixcity_max_repeat_fraction", 0)
    if type(revisit) not in (int, float) or not 0 <= revisit < 1:
        raise ValueError("Invalid MatrixCity repeat fraction")
    cap = s.get("max_batch_frames")
    if cap is not None and (type(cap) is not int or cap < s["frames"][1]):
        raise ValueError("max_batch_frames must cover the longest sequence")
    budget = s["max_tokens_per_dp"]
    if (
        type(budget) is not int
        or budget < s["frames"][0] * ((s["pixels"][1] + PATCH**2 - 1) // PATCH**2)
        or budget < s["frames"][1] * ((s["pixels"][0] + PATCH**2 - 1) // PATCH**2)
    ):
        raise ValueError("Token budget cannot cover the requested frames and pixels")
    return {
        "seed": plan["seed"],
        "max_steps": plan["steps"],
        "data_parallel_world_size": dp,
        "weights": weights,
        "sampler": s,
    }
