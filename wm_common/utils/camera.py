"""Camera vectors use translation, XYZW quaternion and vertical/horizontal field of view."""

import torch

from .rotation import quat_to_rotmat, rotmat_to_quat

CAMERA_POSE_CONVENTIONS = ("w2c", "c2w")


def validate_camera_pose_convention(convention):
    convention = str(convention).lower()
    if convention not in CAMERA_POSE_CONVENTIONS:
        raise ValueError(
            f"camera pose convention must be one of {CAMERA_POSE_CONVENTIONS}, got {convention!r}"
        )
    return convention


def camera_params_to_vector(ext, intr, image_hw=None):
    R = ext[..., :3, :3]
    t = ext[..., :3, 3]
    q = rotmat_to_quat(R)
    h, w = image_hw
    fov_v = 2.0 * torch.atan(h * 0.5 / intr[..., 1, 1])
    fov_u = 2.0 * torch.atan(w * 0.5 / intr[..., 0, 0])
    vec = torch.stack(
        [
            t[..., 0],
            t[..., 1],
            t[..., 2],
            q[..., 0],
            q[..., 1],
            q[..., 2],
            q[..., 3],
            fov_v,
            fov_u,
        ],
        dim=-1,
    ).float()
    return vec


def extrinsics_to_vector(ext):
    R = ext[..., :3, :3]
    t = ext[..., :3, 3]
    q = rotmat_to_quat(R)
    vec = torch.stack(
        [t[..., 0], t[..., 1], t[..., 2], q[..., 0], q[..., 1], q[..., 2], q[..., 3]],
        dim=-1,
    ).float()
    return vec


def vector_to_extrinsics(cam_vec):
    q = cam_vec[..., 3:7]
    t = cam_vec[..., :3]
    R = quat_to_rotmat(q)
    ext = torch.cat([R, t.unsqueeze(-1)], dim=-1)
    return ext


def vector_to_camera_matrices(cam_vec, image_hw=None, build_intr=True):
    intr = None
    t = cam_vec[..., 0:3]
    q = cam_vec[..., 3:7]
    fov_v = cam_vec[..., 7]
    fov_u = cam_vec[..., 8]
    R = quat_to_rotmat(q)
    ext = torch.cat([R, t.unsqueeze(-1)], dim=-1)
    if build_intr:
        h, w = image_hw
        fy = h * 0.5 / torch.tan(fov_v * 0.5)
        fx = w * 0.5 / torch.tan(fov_u * 0.5)
        shape = cam_vec.shape[:-1] + (3, 3)
        intr = torch.zeros(shape, device=cam_vec.device, dtype=cam_vec.dtype)
        intr[..., 0, 0] = fx
        intr[..., 1, 1] = fy
        intr[..., 0, 2] = w * 0.5
        intr[..., 1, 2] = h * 0.5
        intr[..., 2, 2] = 1.0
    return (ext, intr)


def camera_vector_to_pose_matrix(cam_vec):
    ext = vector_to_extrinsics(cam_vec)
    bottom = torch.zeros_like(ext[..., :1, :])
    bottom[..., 0, 3] = 1
    return torch.cat([ext, bottom], dim=-2)


def invert_camera_pose_vector(cam_vec):
    if cam_vec.shape[-1] < 7:
        raise ValueError(
            f"camera vector must contain at least [t(3), quat_xyzw(4)], got shape {tuple(cam_vec.shape)}"
        )
    t = cam_vec[..., :3]
    q = cam_vec[..., 3:7]
    R = quat_to_rotmat(q)
    R_inv = R.transpose(-1, -2)
    t_inv = -(R_inv @ t.unsqueeze(-1)).squeeze(-1)
    q_inv = rotmat_to_quat(R_inv)
    return torch.cat([t_inv, q_inv, cam_vec[..., 7:]], dim=-1)


def convert_camera_pose_vector(cam_vec, src_convention, dst_convention):
    src_convention = validate_camera_pose_convention(src_convention)
    dst_convention = validate_camera_pose_convention(dst_convention)
    if src_convention == dst_convention:
        return cam_vec
    return invert_camera_pose_vector(cam_vec)


def closed_form_inverse_se3(se3: torch.Tensor) -> torch.Tensor:
    """Efficiently invert batched SE(3) matrices of shape (B, 4, 4)."""
    assert se3.ndim == 3 and se3.shape[1:] == (4, 4), f'se3 must be (B, 4, 4), got {se3.shape}'
    R = se3[:, :3, :3]
    t = se3[:, :3, 3]
    Rt = R.transpose(1, 2)
    t_inv = -torch.bmm(Rt, t.unsqueeze(-1)).squeeze(-1)
    out = se3.new_zeros(se3.shape)
    out[:, :3, :3] = Rt
    out[:, :3, 3] = t_inv
    out[:, 3, 3] = 1.0
    return out
