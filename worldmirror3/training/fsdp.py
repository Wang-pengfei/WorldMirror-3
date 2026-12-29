"""FSDP wrap and activation-checkpointing policies for WorldMirror 3."""
from __future__ import annotations

from torch.distributed.fsdp.wrap import CustomPolicy, ModuleWrapPolicy

from worldmirror3.models.heads.camera_head import CameraHead
from worldmirror3.models.heads.dense_head import DPTHead
from worldmirror3.models.layers.dinov3 import DinoV3SelfAttentionBlock

FSDP_NO_WRAP_ATTR = "_fsdp_unsafe_to_wrap"

_WRAP_CLASSES = (
    DinoV3SelfAttentionBlock,
    DPTHead,
    CameraHead,
)

_ACTIVATION_CHECKPOINT_CLASSES = {
    DPTHead,
    CameraHead,
}


def worldmirror_wrap_policy() -> CustomPolicy:
    """Wrap transformer blocks and heads while skipping ``inter_frame_blocks`` marked unsafe.

    ``inter_frame_blocks`` may be invoked through ``forward_serial`` /
    ``forward_register_cross`` (bypassing ``Module.__call__``), so wrapping them
    directly would execute against sharded flat parameters.
    """

    def _should_wrap(module) -> bool:
        if getattr(module, FSDP_NO_WRAP_ATTR, False):
            return False
        return isinstance(module, _WRAP_CLASSES)

    return CustomPolicy(_should_wrap)


def worldmirror_activation_checkpointing_policy() -> ModuleWrapPolicy:
    """Apply FSDP activation checkpointing to prediction heads only.

    Backbone blocks use their own internal ``gradient_checkpoint`` flags to
    avoid double recomputation.
    """
    return ModuleWrapPolicy(_ACTIVATION_CHECKPOINT_CLASSES)
