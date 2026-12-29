"""Device-local discovery. Training negotiates the intersection before creating subgroups."""
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
import inspect
import os
import sys

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class Selection:
    network: str
    backend: str
    cp_backend: str = "torch"
    explicit: bool = False


# Checkpoint recomputation can run on an autograd thread. ContextVars and
# thread-local storage would silently re-select a different kernel there.
_active = {}


def bind(device, selection):
    key = (_device(device), selection.network)
    if key in _active:
        raise RuntimeError(f"Training backend already bound for {key}")
    _active[key] = selection
    return key


def release(key):
    _active.pop(key, None)


def requested(network, value="auto"):
    if network not in ("worldmirror3", "delta3r"):
        raise ValueError(f"Unknown model {network}")
    if value == "auto":
        if network == "delta3r":
            return os.environ.get("DELTA3R_BACKEND", os.environ.get("WM_BACKEND", "auto"))
        return os.environ.get("WM_BACKEND", "auto")
    return value


@lru_cache(None)
def optional(name):
    try:
        return import_module(name)
    except (ImportError, OSError):
        return None


@lru_cache(maxsize=128)
def accepts(fn, *names):
    if not callable(fn):
        return False
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return any(p.kind == p.VAR_KEYWORD for p in params.values()) or all(n in params for n in names)


@lru_cache(None)
def flash(version):
    module = optional("flash_attn_interface" if version == "native" else "flash_attn")
    fn = getattr(module, "flash_attn_func", None)
    args = ("causal", "softmax_scale") if version == "native" else ("causal", "softmax_scale", "dropout_p")
    if accepts(fn, *args):
        return fn
    return None


def magi_api(distributed=False):
    package = sys.modules.get("magi_attention")
    api = getattr(package, "api", None) or optional("magi_attention.api")
    return _compatible_magi(api, distributed)


def _compatible_magi(api, distributed):
    if not distributed:
        return api if accepts(getattr(api, "flex_flash_attn_func", None),
                              "q_ranges", "k_ranges", "attn_type_map", "softmax_scale", "auto_range_merge") else None
    # This is the exact call contract used below the collective boundary.
    # An extension exposing only the local FFA entry point cannot join CP.
    try:
        inspect.signature(getattr(api, "calc_attn", None)).bind(None, None, None, None)
    except (TypeError, ValueError):
        return None
    required = ("SequentialDispatchAlg", "DistAttnConfig", "DispatchConfig")
    if (accepts(getattr(api, "compute_pad_size", None), "total_seqlen_q", "cp_size", "chunk_size")
            and all(callable(getattr(api, attr, None)) for attr in required)
            and callable(getattr(getattr(api, "AttnRanges", None), "from_ranges", None))
            and hasattr(getattr(api, "AttnMaskType", None), "FULL")
            and accepts(getattr(api, "magi_attn_flex_key", None), "q_ranges", "k_ranges",
                        "cp_group_or_mesh", "dist_attn_config", "chunk_size", "pad_size",
                        "attn_mask_type", "total_seqlen_q", "total_seqlen_k")):
        return api
    return None


@lru_cache(None)
def flash_usable(version, device):
    """Load and execute on the bound GPU only. Never retry a failed model call."""
    fn = flash(version)
    if fn is None:
        return False
    with torch.cuda.device(device), torch.no_grad():
        q = torch.zeros((1, 8, 1, 64), device=device, dtype=torch.bfloat16)
        try:
            fn(q, q, q, causal=False, softmax_scale=None)
        except (ImportError, OSError, NotImplementedError):
            return False
        except RuntimeError as error:
            if any(reason in str(error).lower() for reason in (
                    "no kernel image", "invalid device function", "only supports", "unsupported gpu")):
                return False
            raise
    return True


@lru_cache(None)
def _probe(device, network, mode, check_cp):
    caps = {"torch"}
    if device.type != "cuda" or torch.version.hip or (mode == "torch" and not check_cp):
        return frozenset(caps)
    major, minor = torch.cuda.get_device_capability(device)
    if major < 8:
        return frozenset(caps)
    hopper = (major, minor) == (9, 0)
    if mode in ("auto", "fa2") and flash_usable("fa2", device):
        caps.add("fa2")
    if hopper and mode in ("auto", "native") and flash_usable("native", device):
        if network == "worldmirror3" or (magi_api() and optional("triton.language")):
            caps.add("native")
    if hopper and check_cp and magi_api(distributed=True):
        caps.add("magi")
    return frozenset(caps)


def choose(network, mode, cp_mode, caps, cp_size=1):
    if mode not in ("auto", "native", "fa2", "torch") or cp_mode not in ("auto", "torch", "magi"):
        raise ValueError("Use auto/native/fa2/torch for acceleration and auto/torch/magi for CP")
    if mode != "auto" and mode not in caps:
        need = "CUDA SM80+ and flash-attn 2" if mode == "fa2" else "Hopper SM90 and FlashAttention 3"
        if mode == "native" and network == "delta3r":
            need += ", MagiAttention FFA and Triton"
        raise RuntimeError(f"{network} {mode} requires {need} on every rank. Use auto or torch.")
    selected = next(x for x in ("native", "fa2", "torch") if x in caps) if mode == "auto" else mode
    if cp_mode == "magi" and (cp_size < 2 or "magi" not in caps):
        raise RuntimeError("Magi CP requires cp_size > 1, compatible Hopper, precision, NCCL and distributed MagiAttention API on every rank")
    if cp_mode == "auto":
        cp_mode = "magi" if cp_size == 2 and "magi" in caps and selected == "native" else "torch"
    return Selection(network, selected, cp_mode, mode != "auto")


def _device(device):
    d = torch.device(device)
    if d.type == "cuda" and d.index is None:
        d = torch.device("cuda", torch.cuda.current_device())
    return d


@lru_cache(None)
def resolve(device, network, mode):
    caps = _probe(device, network, mode, False)
    return choose(network, mode, "torch", caps)


def current(device, network):
    device = _device(device)
    active = _active.get((device, network))
    if active is not None:
        return active
    return resolve(device, network, requested(network))


def negotiate(device, network, mode, parallel, *, compatible=True, short_plan=True):
    device = _device(device)
    mode = requested(network, mode)
    distributed = dist.is_initialized()
    cp = parallel.cp_backend
    # Limit automatic CP to measured short clips. Other layouts remain opt-in.
    candidate = cp == "magi" or (cp == "auto" and short_plan and parallel.sp_size == 1
                                and parallel.cp_size == 2 and mode in ("native", "auto"))
    check_cp = (compatible and candidate and parallel.cp_size > 1 and distributed
                and dist.is_nccl_available() and dist.get_backend() == "nccl")
    caps = _probe(device, network, mode, check_cp)
    if distributed:
        config = (network, mode, cp, parallel.sp_size, parallel.cp_size, parallel.magi_chunk_size)
        votes = [None] * dist.get_world_size()
        dist.all_gather_object(votes, (config, caps))
        if any(vote != config for vote, _ in votes):
            raise RuntimeError("Inconsistent acceleration or parallel settings across ranks")
        caps = caps.intersection(*(available for _, available in votes))
    return choose(network, mode, cp, caps, parallel.cp_size)
