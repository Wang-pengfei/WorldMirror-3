"""Contracts for explicit selections and dense OpenCV camera batches."""
from dataclasses import dataclass

from .config import DataPolicy


@dataclass(frozen=True)
class Selection:
    """One slot in a step. Indices are local to one scene, in consumption order."""

    source: str
    scene: str
    indices: tuple[int, ...]
    seed: int
    dp_slot: int
    targets: tuple[int, ...] = ()  # positions within indices, not scene frame IDs

    def __post_init__(self):
        object.__setattr__(self, "indices", tuple(self.indices))
        object.__setattr__(self, "targets", tuple(self.targets))
        if not self.source or not self.scene or not self.indices:
            raise ValueError("A selection requires source, scene and view indices")
        if any(type(i) is not int or i < 0 for i in (*self.indices, *self.targets, self.seed, self.dp_slot)):
            raise ValueError("Expected nonnegative integer indices, seed and DP slot")
        if len(set(self.targets)) != len(self.targets) or any(i >= len(self.indices) for i in self.targets):
            raise ValueError("Invalid target positions")
        if len(self.targets) == len(self.indices):
            raise ValueError("At least one input view is required")

    def check(self, policy: DataPolicy, *, available, frame_count: int, min_inputs: int = 1):
        missing = policy.required_inputs.difference(available)
        label = f"{self.source}/{self.scene}"
        if missing:
            raise ValueError(f"{label}: missing {sorted(missing)}")
        self.check_indices(policy, frame_count, min_inputs)

    def check_indices(self, policy, frame_count, min_inputs=1):
        label = f"{self.source}/{self.scene}"
        if type(min_inputs) is not int or min_inputs < 1 or type(frame_count) is not int:
            raise ValueError(f"{label}: invalid frame count or input requirement")
        if max(self.indices) >= frame_count:
            raise ValueError(f"{label}: frame outside scene")
        if policy.selection == "single" and len(self.indices) != 1:
            raise ValueError(f"{label}: single selection needs exactly one view")
        inputs = {i for pos, i in enumerate(self.indices) if pos not in self.targets}
        if len(inputs) < min_inputs:
            raise ValueError(f"{label}: insufficient distinct input views")


def validate_batch(batch, policy: DataPolicy):
    """Preflight a dense [B,V,...] batch. Do not run these reductions in the hot path."""
    import torch

    image = batch.get("img")
    if not isinstance(image, torch.Tensor) or image.ndim != 5 or image.shape[2] != 3:
        raise ValueError("Expected img [B,V,3,H,W]")
    b, v, _, h, w = image.shape
    if min(b, v, h, w) < 1 or (policy.selection == "single" and v != 1):
        raise ValueError("Invalid image dimensions or view count")
    if not image.is_floating_point() or not torch.isfinite(image).all():
        raise ValueError("Expected finite floating-point img")
    shapes = {
        "depthmap": (h, w), "valid_mask": (h, w), "pts3d": (h, w, 3),
        "camera_intrs": (3, 3), "camera_poses": (4, 4), "normals": (h, w, 3),
        "valid_mask_from_enhanced_normal": (h, w),
    }
    required = set()
    if "depth" in policy.required_inputs:
        required.update(("depthmap", "valid_mask"))
    if "camera" in policy.required_inputs:
        required.update(("camera_intrs", "camera_poses"))
    if policy.needs_points:
        required.add("pts3d")
    if policy.supervision & {"normals", "enhanced_normals"} or "valid_mask_from_enhanced_normal" in batch:
        required.add("normals")
    if "enhanced_normals" in policy.supervision:
        required.add("valid_mask_from_enhanced_normal")
    for key, shape in shapes.items():
        if key not in required and key not in batch:
            continue
        value = batch.get(key)
        if not isinstance(value, torch.Tensor) or value.shape != (b, v, *shape):
            raise ValueError(f"Expected {key} with shape {(b, v, *shape)}")
        if key.startswith("valid_mask"):
            if value.dtype != torch.bool:
                raise ValueError(f"Expected boolean {key}")
        elif not value.is_floating_point() or not torch.isfinite(value).all():
            raise ValueError(f"Expected finite floating-point {key}")
    if "camera_intrs" in batch and (batch["camera_intrs"][..., (0, 1), (0, 1)] <= 0).any():
        raise ValueError("Expected positive focal lengths")
    if "camera_poses" in batch:
        pose = batch["camera_poses"]
        if not torch.allclose(pose[..., 3, :], pose.new_tensor([0, 0, 0, 1])):
            raise ValueError("Invalid homogeneous pose row")
        rotation = pose[..., :3, :3].float()
        identity = torch.eye(3, device=rotation.device)
        if (not torch.allclose(rotation.mT @ rotation, identity, atol=1e-3, rtol=0)
                or (torch.linalg.det(rotation) <= 0).any()):
            raise ValueError("Expected a proper camera rotation")
    if "valid_mask" in batch and "depthmap" in batch:
        if (batch["valid_mask"] & (batch["depthmap"] <= 0)).any():
            raise ValueError("Valid pixels must have positive depth")
