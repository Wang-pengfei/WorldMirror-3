from torch import nn

from delta3r.models.dinov3_aggregator import DinoV3Aggregator


class DinoV3AggregatorRuntimeAdapter(nn.Module):
    """Preserve the visual_geometry_transformer.aggregator checkpoint prefix."""

    def __init__(self, **kwargs):
        super().__init__()
        self.aggregator = DinoV3Aggregator(**kwargs)

    def forward(self, images, **kwargs):
        return self.aggregator(images, **kwargs)
