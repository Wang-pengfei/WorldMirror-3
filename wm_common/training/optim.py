import torch
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP


def _unwrapped_name(name: str) -> str:
    return name.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", "")


def clip_grad_norm(module, strategy_model, max_norm: float) -> torch.Tensor:
    """FSDP gradients are local shards; only the root knows the global norm."""
    if isinstance(strategy_model, FSDP):
        return strategy_model.clip_grad_norm_(max_norm=max_norm, norm_type=2.0)
    return torch.nn.utils.clip_grad_norm_(module.parameters(), max_norm=max_norm, norm_type=2.0)
