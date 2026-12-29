from dataclasses import dataclass
from typing import Optional
import torch
from torch import nn
from delta3r import canonical_variant
from delta3r.models.dinov3_delta3r_adapters import DinoV3AggregatorRuntimeAdapter
from delta3r.models.heads.camera_head_straight_relative import RelativeStraightCameraHead
from delta3r.models.heads.dense_head import DPTHead
from delta3r.models.heads.dpt_head_pixelshuffle import DPTHeadPixelShuffle
from wm_common.utils.camera import (
    camera_vector_to_pose_matrix,
    vector_to_camera_matrices,
    validate_camera_pose_convention,
)


@dataclass
class StreamState:
    """Per-sequence caches. Each successful step advances this state in place."""

    kv_cache_list: list
    fda_state_list: list
    camera_cache: dict
    next_frame: int
    frame_shape: tuple


class Delta3R(nn.Module):
    sink_frames = 8
    window_size = 64
    patch_size = 16

    def __init__(self, variant="delta3r"):
        super().__init__()
        variant = canonical_variant(variant)
        newer = variant == "delta3r"
        if not newer and variant != "delta3r_v0":
            raise ValueError(f"Unknown architecture: {variant}")
        self.variant = variant
        self.register_buffer(
            "_camera_param_convention_code",
            torch.tensor(0, dtype=torch.int8),
            persistent=True,
        )
        depth_layers = (4, 11, 17, 23)
        self.visual_geometry_transformer = DinoV3AggregatorRuntimeAdapter(
            patch_size=self.patch_size,
            embed_dim=1024,
            depth=24,
            num_heads=16,
            mlp_ratio=4.0,
            num_register_tokens=16,
            register_attention_block_indices=(0, 3, 5, 8) if newer else (),
            cached_layer_indices=depth_layers,
            causal_type="magi_causal",
            window_size=self.window_size,
            sink_first_chunk=True,
            sink_first_n_chunks=self.sink_frames,
            fda_attention_block_indices=(2, 6, 9, 14, 20),
            fda_kwargs={
                "frames_per_group": 4,
                "expand_v": 1.0,
                "conv_size": 4,
                "allow_neg_eigval": True,
                "short_conv_init": "identity",
            },
            post_fda=not newer,
            post_fda_block_indices=(10, 11, 22, 23),
            post_fda_residual_scale_init=0.1,
        )
        self.cam_head = RelativeStraightCameraHead(
            dim_in=2048,
            patch_start_idx=17,
            attention_mode="magi_causal",
            causal_window_size=self.window_size,
            causal_sink_first_frame=True,
            causal_sink_first_n_frames=self.sink_frames,
            fov_activation="softplus",
            output_pose_convention="w2c",
            relative_hidden_dim=512,
            relative_init_std=0.0,
            relative_compose_mode="associative",
        )
        self.enable_depth_mask = not newer
        if newer:
            self.depth_head = DPTHead(
                dim_in=2048,
                output_dim=2,
                patch_size=self.patch_size,
                activation="exp+expp1",
                enable_depth_mask=False,
                intermediate_layer_idx=depth_layers,
            )
        else:
            self.depth_head = DPTHeadPixelShuffle(
                dim_in=2048,
                output_dim=3,
                patch_size=self.patch_size,
                activation="exp+expp1+linear",
                enable_depth_mask=True,
                intermediate_layer_idx=depth_layers,
            )
        self.eval()

    def forward(self, views):
        images = views["img"]
        tokens, start = self.visual_geometry_transformer(images)
        return self._gen_all_preds(tokens, images, start)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        # Published checkpoints predate the FDA module names.
        for key in list(state_dict):
            if not key.startswith(prefix):
                continue
            name = key[len(prefix):].replace(".post_kda_blocks.", ".post_fda_blocks.")
            target = prefix + name.replace(".attn.kda.", ".attn.fda.")
            if target != key:
                if target in state_dict:
                    raise ValueError(f"Conflicting checkpoint keys: {key}, {target}")
                state_dict[target] = state_dict.pop(key)
        convention_key = prefix + "_camera_param_convention_code"
        if convention_key not in state_dict:
            state_dict[convention_key] = self._camera_param_convention_code
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    @torch.no_grad()
    def prefill(self, prefix):
        """Initialize a sequence from [B,T,3,H,W] and return predictions and state."""
        if prefix.ndim != 5 or not 2 <= prefix.shape[1] <= self.sink_frames:
            raise ValueError(f"Expected 2 to {self.sink_frames} anchor frames")
        depth = self.visual_geometry_transformer.aggregator.depth
        caches = {"kv_cache_list": [None] * depth, "fda_state_list": [None] * depth}
        images = prefix.to(next(self.parameters()).device, non_blocking=True)
        tokens, start = self.visual_geometry_transformer(images, prefill_state=caches)
        preds, camera_cache = self._stream_predictions(
            tokens, images, start, prefill_sink_cache=True
        )
        return preds, StreamState(
            **caches,
            camera_cache=camera_cache,
            next_frame=prefix.shape[1],
            frame_shape=tuple(prefix[:, :1].shape),
        )

    @torch.no_grad()
    def step(self, frame, state: StreamState):
        """Predict one [B,1,3,H,W] frame using the state returned by prefill."""
        if frame.shape != state.frame_shape:
            raise ValueError(
                f"Expected frame shape {state.frame_shape}, got {frame.shape}"
            )
        images = frame.to(next(self.parameters()).device, non_blocking=True)
        tokens, start = self.visual_geometry_transformer(
            images,
            kv_cache_list=state.kv_cache_list,
            past_frame_idx=state.next_frame,
            fda_state_list=state.fda_state_list,
        )
        preds, state.camera_cache = self._stream_predictions(
            tokens,
            images,
            start,
            past_key_values_camera=state.camera_cache,
            use_cache=True,
        )
        state.next_frame += 1
        return preds

    def _stream_predictions(self, tokens, images, start, **camera_kwargs):
        with torch.amp.autocast("cuda", enabled=False):
            preds = self._gen_all_preds(tokens, images, start, skip_cam=True)
            params, cache = self.cam_head(tokens, **camera_kwargs)
        preds["camera_poses"], preds["camera_intrs"] = self.transform_camera_vector(
            params, *images.shape[-2:]
        )
        return preds, cache

    def iter_framewise(self, prefix, remaining):
        """Yield (input, predictions) for the sink prefix, then each new frame."""
        preds, state = self.prefill(prefix)
        yield prefix, preds
        for frame in remaining:
            yield frame, self.step(frame, state)

    def forward_framewise(self, views, offload_outputs_to_cpu=False, output_keys=None):
        imgs = views["img"]
        remaining = (imgs[:, i : i + 1] for i in range(self.sink_frames, imgs.shape[1]))
        chunks = {}
        result = {}
        for batch, predictions in self.iter_framewise(
            imgs[:, : self.sink_frames], remaining
        ):
            for key, value in predictions.items():
                if output_keys is not None and key not in output_keys:
                    continue
                if isinstance(value, torch.Tensor):
                    value = value.detach()
                    if offload_outputs_to_cpu:
                        value = value.cpu()
                    if value.ndim >= 2 and value.shape[1] == batch.shape[1]:
                        chunks.setdefault(key, []).append(value)
                        continue
                result[key] = value
        result.update({key: torch.cat(values, dim=1) for key, values in chunks.items()})
        return result

    def _gen_all_preds(self, token_list, imgs, patch_start_idx, skip_cam=False):
        preds = {}
        if not skip_cam:
            cam_params = self.cam_head(token_list)
            c2w_mat, int_mat = self.transform_camera_vector(
                cam_params, imgs.shape[-2], imgs.shape[-1]
            )
            preds["camera_poses"] = c2w_mat
            preds["camera_intrs"] = int_mat
        if self.enable_depth_mask:
            depth, depth_conf, depth_mask_logits = self.depth_head(
                token_list, images=imgs, patch_start_idx=patch_start_idx
            )
            preds["depth_mask"] = depth_mask_logits.sigmoid()
        else:
            depth, depth_conf = self.depth_head(
                token_list, images=imgs, patch_start_idx=patch_start_idx
            )
        preds["depth"] = depth
        preds["depth_conf"] = depth_conf
        return preds

    def transform_camera_vector(
        self, camera_params, h, w, convention: Optional[str] = None
    ):
        convention = validate_camera_pose_convention(convention or "w2c")
        _, int_mat = vector_to_camera_matrices(camera_params, image_hw=(h, w))
        pose_mat = camera_vector_to_pose_matrix(camera_params)
        if convention == "c2w":
            c2w_mat = pose_mat
        else:
            R = pose_mat[..., :3, :3]
            t = pose_mat[..., :3, 3:]
            c2w_mat = pose_mat.clone()
            c2w_mat[..., :3, :3] = R.transpose(-1, -2)
            c2w_mat[..., :3, 3:] = -R.transpose(-1, -2) @ t
        return (c2w_mat, int_mat)
