from torch import nn

from .auxiliary_depth import AuxiliaryDepthLoss
from .camera import CameraLoss
from .depth import DepthLoss
from .shared_point_scale import SharedPointScale


class Delta3RLoss(nn.Module):
    def __init__(self, layers, *, camera, depth, auxiliary, shared_point_scale, weights):
        super().__init__()
        self.scale = SharedPointScale(**shared_point_scale)
        self.terms = nn.ModuleList([
            CameraLoss(**camera), DepthLoss(**depth),
            *(AuxiliaryDepthLoss(i, j, **auxiliary) for j, i in enumerate(layers)),
        ])
        self.weights = weights

    def forward(self, batch, preds):
        preds, batch, _ = self.scale(preds, batch)
        losses = [term(preds, batch)[0] for term in self.terms]
        total = sum(w * v for w, v in zip(self.weights, losses, strict=True))
        return total, [v.detach().item() for v in losses]
