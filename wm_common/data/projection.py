"""OpenCV Z-depth to camera and world coordinates."""
import numpy as np


def resize_sparse_depth(depth, size, scale):
    """Project observed pixel centers through the crop resize and z-buffer collisions."""
    width, height = size
    y, x = np.nonzero(np.isfinite(depth) & (depth > 0))
    z = depth[y, x]
    # Match the centered fractional margin used when updating the intrinsics.
    mx, my = (np.array(depth.shape[::-1]) * scale - size) / 2
    u = np.floor((x + 0.5) * scale - mx).astype(int)
    v = np.floor((y + 0.5) * scale - my).astype(int)
    valid = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    out = np.full((height, width), np.inf, dtype=depth.dtype)
    np.minimum.at(out, (v[valid], u[valid]), z[valid])
    out[np.isinf(out)] = 0
    return out


def depthmap_to_camera_coordinates(depthmap, camera_intrinsics, pseudo_focal=None):
    """
    Args:
        - depthmap (HxW array):
        - camera_intrinsics: a 3x3 matrix
    Returns:
        pointmap of absolute coordinates (HxWx3 array), and a mask specifying valid pixels.
    """
    camera_intrinsics = np.float32(camera_intrinsics)

    # Compute 3D ray associated with each pixel
    # Strong assumption: there are no skew terms
    assert camera_intrinsics[0, 1] == 0.0
    assert camera_intrinsics[1, 0] == 0.0
    if pseudo_focal is None:
        fu = camera_intrinsics[0, 0]
        fv = camera_intrinsics[1, 1]
    else:
        assert pseudo_focal.shape == depthmap.shape
        fu = fv = pseudo_focal
    cu = camera_intrinsics[0, 2]
    cv = camera_intrinsics[1, 2]

    X_cam = _camera_points(depthmap, fu, fv, cu, cv)

    valid_mask = depthmap > 0
    return X_cam, valid_mask


def depthmap_to_absolute_camera_coordinates(
    depthmap, camera_intrs, camera_poses, **kw
):
    """
    Args:
        - depthmap (HxW array):
        - camera_intrs: a 3x3 matrix
        - camera_poses: a 4x3 or 4x4 cam2world matrix
    Returns:
        pointmap of absolute coordinates (HxWx3 array), and a mask specifying valid pixels.
    """
    X_cam, valid_mask = depthmap_to_camera_coordinates(depthmap, camera_intrs)

    R_cam2world = camera_poses[:3, :3]
    t_cam2world = camera_poses[:3, 3]

    # Express in absolute coordinates (invalid depth values)
    X_world = (
        np.einsum("ik, vuk -> vui", R_cam2world, X_cam) + t_cam2world[None, None, :]
    )
    return X_world, valid_mask

def _camera_points(depth, fx, fy, cx, cy):
    y, x = np.indices(depth.shape[-2:])
    return np.stack(((x - cx) * depth / fx, (y - cy) * depth / fy, depth),
                    axis=-1).astype(np.float32)


def unproject_sequence(depth, intrinsics, poses):
    """Use the same pixel centers for one native view and for [V,H,W] clips."""
    k = intrinsics[:, None, None]
    local = _camera_points(depth, k[..., 0, 0], k[..., 1, 1], k[..., 0, 2], k[..., 1, 2])
    return np.einsum("tik,tvuk->tvui", poses[:, :3, :3], local) + poses[:, None, None, :3, 3]
