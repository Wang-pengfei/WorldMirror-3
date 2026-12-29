"""Shape utilities for the DINOv3-style layer stack."""
from typing import List, Tuple
import torch
from torch import Tensor


def cat_keep_shapes(x_list: List[Tensor]) -> Tuple[Tensor, List[torch.Size], List[int]]:
    """Flatten tensors to ``[tokens, C]`` and concatenate them, keeping shapes for :func:`uncat_with_shapes`."""
    shapes = [x.shape for x in x_list]
    num_tokens = [x.select(dim=-1, index=0).numel() for x in x_list]
    flattened = torch.cat([x.flatten(0, -2) for x in x_list])
    return (flattened, shapes, num_tokens)


def uncat_with_shapes(flattened: Tensor, shapes: List[torch.Size], num_tokens: List[int]) -> List[Tensor]:
    """Inverse of :func:`cat_keep_shapes`. The last dimension of ``flattened`` may differ from the input."""
    outputs_splitted = torch.split_with_sizes(flattened, num_tokens, dim=0)
    shapes_adjusted = [shape[:-1] + torch.Size([flattened.shape[-1]]) for shape in shapes]
    outputs_reshaped = [o.reshape(shape) for o, shape in zip(outputs_splitted, shapes_adjusted)]
    return outputs_reshaped
