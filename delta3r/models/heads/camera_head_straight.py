from typing import List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from delta3r.models.layers.dinov3 import (
    DinoV3LayerScale,
    DinoV3LinearKMaskedBias,
    DinoV3SelfAttentionBlock,
    MagiCausalDinoV3SelfAttention,
)
from wm_common.utils.camera import validate_camera_pose_convention


class StraightCameraHead(nn.Module):
    def __init__(
        self,
        dim_in: int = 2048,
        patch_start_idx: int = 17,
        trunk_depth: int = 4,
        num_heads: int = 16,
        ffn_ratio: float = 4.0,
        init_values: Optional[float] = 1e-05,
        mlp_hidden_ratio: int = 2,
        out_dim: int = 9,
        attention_mode: str = "bidirectional",
        causal_window_size: int = 0,
        causal_sink_first_frame: bool = True,
        causal_sink_first_n_frames: int = 1,
        fov_activation: str = "relu",
        output_pose_convention: str = "w2c",
    ) -> None:
        super().__init__()
        if patch_start_idx <= 0:
            raise ValueError(f"patch_start_idx must be positive, got {patch_start_idx}")
        if attention_mode not in ("bidirectional", "magi_causal"):
            raise ValueError(
                f"attention_mode must be 'bidirectional' or 'magi_causal', got {attention_mode!r}."
            )
        if int(causal_window_size) < 0:
            raise ValueError("causal_window_size must be >= 0")
        if int(causal_sink_first_n_frames) < 0:
            raise ValueError("causal_sink_first_n_frames must be >= 0")
        if fov_activation not in ("relu", "softplus"):
            raise ValueError(
                f"fov_activation must be 'relu' or 'softplus', got {fov_activation!r}."
            )
        output_pose_convention = validate_camera_pose_convention(output_pose_convention)
        self.depth = trunk_depth
        self.patch_start_idx = int(patch_start_idx)
        self.attention_mode = str(attention_mode)
        self.causal_window_size = int(causal_window_size)
        self.causal_sink_first_frame = bool(causal_sink_first_frame)
        self.causal_sink_first_n_frames = int(causal_sink_first_n_frames)
        self.fov_activation = str(fov_activation)
        self.output_pose_convention = output_pose_convention
        self.token_norm = nn.LayerNorm(dim_in, eps=1e-05)
        trunk_attn_class = (
            MagiCausalDinoV3SelfAttention
            if self.attention_mode == "magi_causal"
            else None
        )
        trunk_attn_kwargs = (
            {
                "chunk_seq_length": self.patch_start_idx,
                "k_chunk_seq_length": self.patch_start_idx,
                "window_size": self.causal_window_size,
                "sink_first_chunk": self.causal_sink_first_frame,
                "sink_first_n_chunks": self.causal_sink_first_n_frames,
                "block_sink_tokens": 0,
            }
            if trunk_attn_class is not None
            else None
        )
        self.trunk = nn.ModuleList(
            [
                DinoV3SelfAttentionBlock(
                    dim=dim_in,
                    num_heads=num_heads,
                    ffn_ratio=ffn_ratio,
                    qkv_bias=True,
                    proj_bias=True,
                    ffn_bias=True,
                    init_values=init_values,
                    use_qk_norm=False,
                    mask_k_bias=True,
                    **(
                        {
                            "attn_class": trunk_attn_class,
                            "attn_extra_kwargs": trunk_attn_kwargs,
                        }
                        if trunk_attn_class is not None
                        else {}
                    ),
                )
                for _ in range(trunk_depth)
            ]
        )
        self.trunk_norm = nn.LayerNorm(dim_in, eps=1e-05)
        if mlp_hidden_ratio < 1:
            raise ValueError(f"mlp_hidden_ratio must be >= 1, got {mlp_hidden_ratio}")
        hidden = dim_in // mlp_hidden_ratio
        self.camera_branch = nn.Sequential(
            nn.Linear(dim_in, hidden, bias=True),
            nn.GELU(),
            nn.Linear(hidden, out_dim, bias=True),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
                if (
                    isinstance(m, DinoV3LinearKMaskedBias)
                    and getattr(m, "bias_mask", None) is not None
                ):
                    o = m.out_features
                    m.bias_mask.fill_(1)
                    m.bias_mask[o // 3 : 2 * o // 3].fill_(0)
            elif isinstance(m, nn.LayerNorm):
                m.reset_parameters()
            elif isinstance(m, DinoV3LayerScale):
                m.reset_parameters()

    def forward(
        self,
        feat_seq: List[Optional[torch.Tensor]],
        past_key_values_camera: Optional[list] = None,
        use_cache: bool = False,
        prefill_sink_cache: bool = False,
    ):
        if (use_cache or prefill_sink_cache) and self.attention_mode != "magi_causal":
            raise NotImplementedError(
                "StraightCameraHead KV cache requires attention_mode='magi_causal'."
            )
        if use_cache and prefill_sink_cache:
            raise ValueError("use_cache and prefill_sink_cache are mutually exclusive")
        if past_key_values_camera is not None and (not use_cache):
            raise ValueError(
                "past_key_values_camera is only valid when use_cache=True."
            )
        tokens = feat_seq[-1]
        if tokens is None:
            raise ValueError(
                "Aggregator did not cache the final layer, which StraightCameraHead needs."
            )
        patch_start_idx = self.patch_start_idx
        batch_size, num_frames, num_tokens, channels = tokens.shape
        if patch_start_idx > num_tokens:
            raise ValueError(
                f"patch_start_idx ({patch_start_idx}) exceeds token length ({num_tokens})"
            )
        if tokens.dtype != torch.float32:
            tokens = tokens.float()
        flat = tokens[:, :, :patch_start_idx].reshape(
            batch_size, num_frames * patch_start_idx, channels
        )
        flat = self.token_norm(flat)
        if use_cache:
            if num_frames != 1:
                raise ValueError(
                    f"StraightCameraHead cache mode expects one frame per call; got num_frames={num_frames}."
                )
            if past_key_values_camera is None:
                past_key_values_camera = [None] * self.depth
            if len(past_key_values_camera) != self.depth:
                raise ValueError(
                    f"past_key_values_camera length must equal trunk depth ({self.depth}), got {len(past_key_values_camera)}."
                )
            new_cache = []
            for idx, block in enumerate(self.trunk):
                out_kv = {}
                flat = block(
                    flat,
                    None,
                    causal_kwargs={
                        "window_size": self.causal_window_size,
                        "sink_first_chunk": self.causal_sink_first_frame,
                        "sink_first_n_chunks": self.causal_sink_first_n_frames,
                        "block_sink_tokens": 0,
                        "detach_cache": False,
                    },
                    kv_cache=past_key_values_camera[idx],
                    out_kv=out_kv,
                )
                new_cache.append(out_kv["cache"])
            past_key_values_camera = new_cache
        else:
            prefill_cache = [] if prefill_sink_cache else None
            for block in self.trunk:
                if prefill_cache is not None:
                    from delta3r.models.layers.dinov3.attention import (
                        make_bidir_sink_prefill_cache,
                    )

                    flat, k_prefill, v_prefill = block(
                        flat, None, forward_mode="sink_prefill"
                    )
                    prefill_cache.append(
                        make_bidir_sink_prefill_cache(
                            k_prefill,
                            v_prefill,
                            sink_frames=num_frames,
                            tokens_per_frame=patch_start_idx,
                        )
                    )
                else:
                    flat = block(flat, None)
        flat = flat.reshape(batch_size, num_frames, patch_start_idx, channels)
        camera_tokens = self.trunk_norm(flat[:, :, 0])
        camera_descriptors = self.camera_branch[1](self.camera_branch[0](camera_tokens))
        cam_params_flat = _apply_camera_activation(
            self.camera_branch[2](camera_descriptors),
            fov_activation=self.fov_activation,
        )
        cache = past_key_values_camera if use_cache else prefill_cache
        return cam_params_flat, camera_descriptors, cache


def _apply_camera_activation(
    raw_camera: torch.Tensor, *, fov_activation: str = "relu"
) -> torch.Tensor:
    translation = raw_camera[..., :3]
    quaternion = raw_camera[..., 3:7]
    real_part = quaternion[..., 3:4]
    quaternion = torch.where(real_part < 0, -quaternion, quaternion)
    raw_fov = raw_camera[..., 7:]
    if fov_activation == "relu":
        fov = F.relu(raw_fov) + 0.01
    elif fov_activation == "softplus":
        fov = F.softplus(raw_fov) + 0.01
    else:
        raise ValueError(
            f"fov_activation must be 'relu' or 'softplus', got {fov_activation!r}."
        )
    return torch.cat([translation, quaternion, fov], dim=-1)
