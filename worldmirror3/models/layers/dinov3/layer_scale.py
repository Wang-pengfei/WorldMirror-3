"""Per-feature learnable residual scaling used inside DINOv3 transformer blocks."""
from typing import Union
import torch
from torch import Tensor, nn


class DinoV3LayerScale(nn.Module):
    """Element-wise multiplication by a learnable vector ``gamma``."""

    def __init__(self, dim: int, init_values: Union[float, Tensor] = 1e-05, inplace: bool = False, device=None) -> None:
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(torch.empty(dim, device=device))
        self.init_values = init_values
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.constant_(self.gamma, self.init_values)

    def forward(self, x: Tensor) -> Tensor:
        return x.mul_(self.gamma) if self.inplace else x * self.gamma
