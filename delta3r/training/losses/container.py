import torch.nn as nn


class BaseLoss(nn.Module):
    def forward(self, *args, **kwargs):
        return self.compute_loss(*args, **kwargs)
