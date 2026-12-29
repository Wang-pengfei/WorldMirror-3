"""Dense attention only. Model-specific layouts, masks and recurrence stay in their models."""
import torch
from torch.nn import functional as F

from .backend import accepts, current, flash


def dense(q, k, v, dropout_p=0.0, causal=False, *, network, softmax_scale=None):
    choice = current(q.device, network)
    version = choice.backend
    deterministic = torch.are_deterministic_algorithms_enabled()
    supported = (q.is_cuda and q.dtype in (torch.bfloat16, torch.float16)
                 and q.dtype == k.dtype == v.dtype and q.ndim == k.ndim == v.ndim == 4
                 and q.size(-1) == k.size(-1) == v.size(-1) and q.size(-1) % 8 == 0
                 and q.size(-1) <= 256 and (not causal or q.size(1) == k.size(1))
                 and not (version == "native" and dropout_p))
    if version != "torch":
        fn = flash(version)
        can_set_determinism = accepts(fn, "deterministic")
        if supported and (not deterministic or can_set_determinism):
            kwargs = dict(causal=causal, softmax_scale=softmax_scale)
            if version == "fa2":
                kwargs["dropout_p"] = dropout_p
            if can_set_determinism:
                kwargs["deterministic"] = deterministic
            out = fn(q, k, v, **kwargs)
            return out[0] if isinstance(out, tuple) else out
        if choice.explicit:
            raise RuntimeError(f"{version} incompatible with {q.dtype}, head_dim={q.size(-1)}, "
                               f"dropout={dropout_p}, causal={causal}, deterministic={deterministic}")
    return F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        dropout_p=dropout_p, is_causal=causal, scale=softmax_scale,
    ).transpose(1, 2)
