"""Delta3R training heads. Keep the inference module and checkpoint names intact."""
from contextlib import nullcontext

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from delta3r.models.delta3r import Delta3R
from .lowres_depth_probe import LowResDepthProbe


class Delta3RTraining(Delta3R):
    layers = (16, 20)

    def __init__(self):
        super().__init__()
        agg = self.visual_geometry_transformer.aggregator
        agg.cached_layer_indices.update(self.layers)
        self.depth_head_aux = nn.ModuleDict({
            f"l{i}": LowResDepthProbe(2048, self.patch_size, i) for i in self.layers
        })
        self.train()

    def checkpoint_blocks(self):
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

        agg = self.visual_geometry_transformer.aggregator
        for blocks in (agg.patch_embed.blocks, agg.frame_blocks, agg.inter_frame_blocks):
            for i, block in enumerate(blocks):
                blocks[i] = checkpoint_wrapper(block)

    def forward(self, images, *, offload=False, parallel=None):
        # Keep shared DPT inputs on device across the eight-frame chunks.
        with torch.autograd.graph.save_on_cpu() if offload else nullcontext():
            tokens, start = self.visual_geometry_transformer(images, parallel=parallel)
        cams = torch.cat([tokens[i][:, :, :start] for i in (*self.layers, -1)])
        cameras = self.cam_head([cams]).unflatten(0, (3, len(images)))
        preds = dict(camera_params=cameras[-1], extra_camera_params=cameras[:-1])
        # Recompute each chunk separately to bound DPT memory in backward.
        chunks = [
            checkpoint(self.depth_head._forward_impl, tokens, images, start, i,
                       min(i + 8, images.size(1)), use_reentrant=False)
            for i in range(0, images.size(1), 8)
        ]
        preds["depth"], preds["depth_conf"] = [torch.cat(values, 1) for values in zip(*chunks)]
        for name, head in self.depth_head_aux.items():
            key = f"depth_aux_{name}"
            preds[key], preds[key + "_conf"] = head(tokens, images, start)
        return preds
