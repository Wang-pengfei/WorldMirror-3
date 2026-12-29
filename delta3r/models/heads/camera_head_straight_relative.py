from __future__ import annotations
from typing import List, Optional
import torch
import torch.nn as nn
from delta3r.models.heads.camera_head_straight import StraightCameraHead
from wm_common.utils.camera import convert_camera_pose_vector
from wm_common.utils.rotation import rotmat_to_quat


def _rigid_inverse(matrix: torch.Tensor) -> torch.Tensor:
    rotation = matrix[..., :3, :3]
    translation = matrix[..., :3, 3:]
    result = matrix.clone()
    rotation_t = rotation.transpose(-1, -2)
    result[..., :3, :3] = rotation_t
    result[..., :3, 3:] = -(rotation_t @ translation)
    return result


def _quat_to_matrix_safe(quaternion: torch.Tensor, eps: float = 1e-08) -> torch.Tensor:
    identity_q = torch.zeros_like(quaternion)
    identity_q[..., 3] = 1.0
    norm = torch.linalg.vector_norm(quaternion, dim=-1, keepdim=True)
    quaternion = torch.where(norm > eps, quaternion / norm.clamp_min(eps), identity_q)
    x, y, z, w = quaternion.unbind(dim=-1)
    two = quaternion.new_tensor(2.0)
    return torch.stack(
        (
            1 - two * (y * y + z * z),
            two * (x * y - z * w),
            two * (x * z + y * w),
            two * (x * y + z * w),
            1 - two * (x * x + z * z),
            two * (y * z - x * w),
            two * (x * z - y * w),
            two * (y * z + x * w),
            1 - two * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(quaternion.shape[:-1] + (3, 3))


def _left_cumulative_matmul_sequential(
    anchor: torch.Tensor, steps: torch.Tensor
) -> torch.Tensor:
    absolute = [anchor]
    for index in range(steps.shape[1]):
        absolute.append(absolute[-1] @ steps[:, index])
    return torch.stack(absolute, dim=1)


def _left_cumulative_matmul_associative(
    anchor: torch.Tensor, steps: torch.Tensor
) -> torch.Tensor:
    if steps.shape[1] == 0:
        return anchor[:, None]
    if steps.shape[1] == 1:
        return torch.cat([anchor[:, None], anchor[:, None] @ steps], dim=1)
    num_steps = steps.shape[1]
    paired_count = num_steps // 2
    paired = steps[:, 0 : 2 * paired_count : 2] @ steps[:, 1 : 2 * paired_count : 2]
    if paired_count > 0:
        grouped_prefixes = _left_cumulative_matmul_associative(
            paired[:, 0], paired[:, 1:]
        )
    even_tail = steps[:, 2::2]
    even_prefixes = torch.cat(
        [steps[:, :1], grouped_prefixes[:, : even_tail.shape[1]] @ even_tail], dim=1
    )
    odd_prefixes = grouped_prefixes
    interleaved = torch.stack(
        [even_prefixes[:, :paired_count], odd_prefixes], dim=2
    ).flatten(1, 2)
    prefixes = (
        torch.cat([interleaved, even_prefixes[:, -1:]], dim=1)
        if num_steps % 2
        else interleaved
    )
    return torch.cat([anchor[:, None], anchor[:, None] @ prefixes], dim=1)


class RelativeStraightCameraHead(StraightCameraHead):
    def __init__(
        self,
        *args,
        relative_hidden_dim: int = 512,
        relative_init_std: float = 0.0,
        relative_compose_mode: str = "sequential",
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        if relative_hidden_dim <= 0:
            raise ValueError("relative_hidden_dim must be positive")
        if relative_compose_mode not in ("sequential", "associative"):
            raise ValueError(
                f"relative_compose_mode must be 'sequential' or 'associative', got {relative_compose_mode!r}"
            )
        self.relative_compose_mode = str(relative_compose_mode)
        descriptor_dim = self.camera_branch[0].out_features
        pair_dim = descriptor_dim * 4
        self.relative_pair_mlp = nn.Sequential(
            nn.LayerNorm(pair_dim),
            nn.Linear(pair_dim, relative_hidden_dim),
            nn.GELU(),
            nn.Linear(relative_hidden_dim, relative_hidden_dim),
            nn.GELU(),
        )
        self.relative_delta_t = nn.Linear(relative_hidden_dim, 3)
        self.relative_delta_q = nn.Linear(relative_hidden_dim, 4)
        self._init_relative_weights(float(relative_init_std))

    def _init_relative_weights(self, final_std: float) -> None:
        for module in self.relative_pair_mlp.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        if final_std > 0:
            nn.init.normal_(self.relative_delta_t.weight, std=final_std)
            nn.init.normal_(self.relative_delta_q.weight, std=final_std)
        else:
            nn.init.zeros_(self.relative_delta_t.weight)
            nn.init.zeros_(self.relative_delta_q.weight)
        nn.init.zeros_(self.relative_delta_t.bias)
        nn.init.zeros_(self.relative_delta_q.bias)
        with torch.no_grad():
            self.relative_delta_q.bias[3] = 1.0

    def _seed_to_c2w(self, seed: torch.Tensor) -> torch.Tensor:
        native = torch.zeros(
            seed.shape[:-1] + (4, 4), device=seed.device, dtype=seed.dtype
        )
        native[..., :3, :3] = _quat_to_matrix_safe(seed[..., 3:7])
        native[..., :3, 3] = seed[..., :3]
        native[..., 3, 3] = 1.0
        return (
            native if self.output_pose_convention == "c2w" else _rigid_inverse(native)
        )

    def _c2w_to_output_vector(
        self,
        c2w: torch.Tensor,
        fov: torch.Tensor,
        quaternion_norm: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        vector = torch.cat(
            [c2w[..., :3, 3], rotmat_to_quat(c2w[..., :3, :3]), fov], dim=-1
        )
        vector = convert_camera_pose_vector(vector, "c2w", self.output_pose_convention)
        if quaternion_norm is not None:
            vector = torch.cat(
                [vector[..., :3], vector[..., 3:7] * quaternion_norm, vector[..., 7:]],
                dim=-1,
            )
        return vector

    def _predict_correction(
        self, previous_descriptor: torch.Tensor, current_descriptor: torch.Tensor
    ):
        scene_descriptor = torch.cat(
            [
                previous_descriptor,
                current_descriptor,
                current_descriptor - previous_descriptor,
                current_descriptor * previous_descriptor,
            ],
            dim=-1,
        )
        hidden = self.relative_pair_mlp(scene_descriptor)
        translation_residual = self.relative_delta_t(hidden)
        rotation_residual = _quat_to_matrix_safe(self.relative_delta_q(hidden))
        return (translation_residual, rotation_residual)

    def _apply_correction(
        self,
        base_delta: torch.Tensor,
        translation_residual: torch.Tensor,
        rotation_residual: torch.Tensor,
    ) -> torch.Tensor:
        refined = torch.zeros(
            translation_residual.shape[:-1] + (4, 4),
            device=translation_residual.device,
            dtype=translation_residual.dtype,
        )
        refined[..., :3, :3] = base_delta[..., :3, :3] @ rotation_residual
        base_translation = base_delta[..., :3, 3]
        refined[..., :3, 3] = base_translation + translation_residual
        refined[..., 3, 3] = 1.0
        return refined

    def _compose_full(
        self,
        seed: torch.Tensor,
        descriptors: torch.Tensor,
    ):
        frames = seed.shape[1]
        seed_c2w = self._seed_to_c2w(seed)
        if frames > 1:
            base_delta = _rigid_inverse(seed_c2w[:, :-1]) @ seed_c2w[:, 1:]
            translation_residual, rotation_residual = self._predict_correction(
                descriptors[:, :-1], descriptors[:, 1:]
            )
            relative_steps = self._apply_correction(
                base_delta, translation_residual, rotation_residual
            )
            if self.relative_compose_mode == "associative":
                absolute = _left_cumulative_matmul_associative(
                    seed_c2w[:, 0], relative_steps
                )
            else:
                absolute = _left_cumulative_matmul_sequential(
                    seed_c2w[:, 0], relative_steps
                )
        else:
            absolute = seed_c2w[:, :1]
        quaternion_norm = torch.linalg.vector_norm(
            seed[..., 3:7], dim=-1, keepdim=True
        ).clamp_min(1e-08)
        return self._c2w_to_output_vector(absolute, seed[..., 7:], quaternion_norm)

    def _compose_streaming(
        self,
        seed: torch.Tensor,
        descriptor: torch.Tensor,
        pose_state: Optional[dict],
    ):
        if seed.shape[1] != 1:
            raise ValueError("streaming relative camera head expects one frame")
        seed_c2w = self._seed_to_c2w(seed)[:, 0]
        if descriptor.shape[1] != 1:
            raise ValueError("streaming relative camera head expects one descriptor")
        descriptor = descriptor[:, 0]
        if pose_state is None:
            absolute = seed_c2w
        else:
            previous_seed_c2w = pose_state["previous_seed_c2w"].to(seed)
            previous_descriptor = pose_state["previous_descriptor"].to(descriptor)
            previous_absolute = pose_state["previous_absolute_c2w"].to(seed)
            base_delta = _rigid_inverse(previous_seed_c2w) @ seed_c2w
            translation_residual, rotation_residual = self._predict_correction(
                previous_descriptor, descriptor
            )
            relative = self._apply_correction(
                base_delta, translation_residual, rotation_residual
            )
            absolute = previous_absolute @ relative
        quaternion_norm = torch.linalg.vector_norm(
            seed[..., 3:7], dim=-1, keepdim=True
        ).clamp_min(1e-08)
        output = self._c2w_to_output_vector(
            absolute[:, None], seed[..., 7:], quaternion_norm
        )
        state = {
            "previous_seed_c2w": seed_c2w.detach(),
            "previous_descriptor": descriptor.detach(),
            "previous_absolute_c2w": absolute.detach(),
        }
        return output, state

    def forward(
        self,
        feat_seq: List[Optional[torch.Tensor]],
        past_key_values_camera=None,
        use_cache: bool = False,
        prefill_sink_cache: bool = False,
    ):
        pose_state = None
        trunk_cache = past_key_values_camera
        if isinstance(past_key_values_camera, dict):
            trunk_cache = past_key_values_camera.get("trunk")
            pose_state = past_key_values_camera.get("pose")
        seed, descriptors, returned_cache = super().forward(
            feat_seq,
            past_key_values_camera=trunk_cache,
            use_cache=use_cache,
            prefill_sink_cache=prefill_sink_cache,
        )
        if use_cache:
            primary, pose_state = self._compose_streaming(seed, descriptors, pose_state)
        else:
            primary = self._compose_full(seed, descriptors)
            if prefill_sink_cache:
                seed_c2w = self._seed_to_c2w(seed)
                pose_state = {
                    "previous_seed_c2w": seed_c2w[:, -1].detach(),
                    "previous_descriptor": descriptors[:, -1].detach(),
                    "previous_absolute_c2w": self._seed_to_c2w(primary)[:, -1].detach(),
                }
        if use_cache or prefill_sink_cache:
            return primary, {"trunk": returned_cache, "pose": pose_state}
        return primary
