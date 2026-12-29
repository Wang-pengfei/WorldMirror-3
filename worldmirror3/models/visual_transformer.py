"""Visual geometry transformer: the DINOv3 aggregator behind the WorldMirror interface."""
from typing import List, Optional, Sequence, Tuple
from torch import Tensor, nn
from worldmirror3.models.aggregator import DinoV3Aggregator


class VisualGeometryTransformer(nn.Module):
    """Wrap :class:`DinoV3Aggregator` and return ``(token_list, patch_start_idx)``.

    Intermediate camera tokens produced by the aggregator are kept in
    ``_extra_cam_tokens`` for the camera head.
    """

    def __init__(
        self,
        patch_size: int = 16,
        embed_dim: int = 1024,
        depth: int = 24,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        num_register_tokens: int = 16,
        register_attention_block_indices=(2, 6, 9, 14, 20),
        cached_layer_indices=(4, 11, 17, 23),
        eval_keep_cached_indices: Optional[Sequence[int]] = None,
        extra_cam_token_idxs: Optional[List[int]] = None,
        enable_cond: bool = False,
        cond_methods: Sequence[str] = ('token', 'pow3r', 'token'),
        img_size: int = 224,
        register_attn_mode: str = 'register',
        ds4_conv_kernel: Tuple[int, int] = (2, 2),
        enable_serial_attn: bool = False,
        serial_layers: Sequence[int] = (),
        serial_update_layers: Sequence[int] = (15, 19),
        serial_patch_size=512,
        serial_include_prefix_kv: bool = False,
        serial_register_see_patch: bool = False,
        serial_prefix_kv_scope: str = 'all',
        serial_replaces_inter_frame: bool = True,
        separate_camera_condition_tokens: bool = False,
        intr_cond_dim: int = 4,
        patch_encoder_gradient_checkpoint: bool = False,
        gradient_checkpoint: bool = False,
        serial_gradient_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.aggregator = DinoV3Aggregator(
            patch_size=patch_size,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            num_register_tokens=num_register_tokens,
            register_attention_block_indices=register_attention_block_indices,
            cached_layer_indices=cached_layer_indices,
            eval_keep_cached_indices=eval_keep_cached_indices,
            extra_cam_token_idxs=extra_cam_token_idxs,
            enable_cond=enable_cond,
            cond_methods=cond_methods,
            img_size=img_size,
            register_attn_mode=register_attn_mode,
            ds4_conv_kernel=ds4_conv_kernel,
            enable_serial_attn=enable_serial_attn,
            serial_layers=serial_layers,
            serial_update_layers=serial_update_layers,
            serial_patch_size=serial_patch_size,
            serial_include_prefix_kv=serial_include_prefix_kv,
            serial_register_see_patch=serial_register_see_patch,
            serial_prefix_kv_scope=serial_prefix_kv_scope,
            serial_replaces_inter_frame=serial_replaces_inter_frame,
            separate_camera_condition_tokens=separate_camera_condition_tokens,
            intr_cond_dim=intr_cond_dim,
            patch_encoder_gradient_checkpoint=patch_encoder_gradient_checkpoint,
            gradient_checkpoint=gradient_checkpoint,
            serial_gradient_checkpoint=serial_gradient_checkpoint,
        )
        self.enable_cond = bool(enable_cond)
        self.separate_camera_condition_tokens = bool(separate_camera_condition_tokens)
        self._extra_cam_tokens: Optional[List[Tensor]] = None
        self.patch_token_start: int = self.aggregator.patch_token_start

    def forward(
        self,
        images: Tensor,
        priors: Optional[Tuple[Optional[Tensor], Optional[Tensor], Optional[Tensor]]] = None,
        cond_flags: Optional[Sequence[int]] = None,
        return_aux: bool = False,
        camera_cache: Optional[dict] = None,
        shard=None,
    ):
        tokens, patch_start_idx, extra_cam_tokens = self.aggregator(
            images, priors=priors, cond_flags=cond_flags, return_aux=return_aux,
            camera_cache=camera_cache, shard=shard,
        )
        self._extra_cam_tokens = extra_cam_tokens
        return (tokens, patch_start_idx)

    def set_serial_provider(self, provider) -> None:
        """Forward the serialization-order provider to the aggregator."""
        self.aggregator.set_serial_provider(provider)


__all__ = ['VisualGeometryTransformer']
