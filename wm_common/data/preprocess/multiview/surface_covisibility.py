"""Surface-aware depth co-visibility primitives.

Plain z-depth agreement can incorrectly match two nearby but different
surfaces, especially the opposite sides of a thin wall: at 10 metres a 5%
relative tolerance accepts a 50 cm depth discrepancy.  The routines here
instead require a source point to agree with the *same local target surface*:

* source and target depth points must lie on each other's tangent planes within
  a small metric tolerance; and
* their consistently oriented world-space surface normals must agree.

This rejects opposite wall faces and adjacent perpendicular faces even when
their low-resolution depth samples happen to be close along the target ray.
"""

from __future__ import annotations

import numpy as np


def bilinear_sample(image, u, v):
    """Bilinearly sample ``image`` at floating pixel coordinates."""
    image = np.asarray(image)
    height, width = image.shape[:2]
    u = np.clip(np.asarray(u, dtype=np.float64), 0, width - 1 - 1e-6)
    v = np.clip(np.asarray(v, dtype=np.float64), 0, height - 1 - 1e-6)
    x0 = np.floor(u).astype(np.int64)
    y0 = np.floor(v).astype(np.int64)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    wx = u - x0
    wy = v - y0
    if image.ndim == 3:
        wx = wx[:, None]
        wy = wy[:, None]
    return (
        image[y0, x0] * (1 - wx) * (1 - wy)
        + image[y0, x1] * wx * (1 - wy)
        + image[y1, x0] * (1 - wx) * wy
        + image[y1, x1] * wx * wy
    )


def rgb_texture_std(rgb, kernel_size=7):
    """Local grayscale standard deviation used as a texture-confidence map."""
    import cv2

    rgb = np.asarray(rgb, dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mean = cv2.boxFilter(gray, -1, (kernel_size, kernel_size))
    square_mean = cv2.boxFilter(
        gray * gray, -1, (kernel_size, kernel_size)
    )
    return np.sqrt(np.maximum(square_mean - mean * mean, 0.0))


def depth_to_camera_points(depth, intrinsic):
    """Dense OpenCV-camera point map ``[H,W,3]`` from metric z-depth."""
    depth = np.asarray(depth, dtype=np.float64)
    intrinsic = np.asarray(intrinsic, dtype=np.float64)
    height, width = depth.shape
    yy, xx = np.mgrid[:height, :width]
    points = np.empty((height, width, 3), dtype=np.float64)
    points[..., 0] = (
        (xx - intrinsic[0, 2]) / intrinsic[0, 0] * depth
    )
    points[..., 1] = (
        (yy - intrinsic[1, 2]) / intrinsic[1, 1] * depth
    )
    points[..., 2] = depth
    return points


def depth_to_camera_normals(
    depth,
    intrinsic,
    *,
    depth_jump_abs_m=0.05,
    depth_jump_rel=0.03,
):
    """Estimate consistently oriented camera-space normals from metric depth.

    Central differences are used only where the four neighbours stay on a
    locally continuous depth surface.  Normals are oriented so their dot
    product with the camera ray is positive (away from the observing camera).
    Thus the two physical sides of a wall receive opposite world-space normals.
    Invalid normals are encoded as zero.
    """
    depth = np.asarray(depth, dtype=np.float64)
    points = depth_to_camera_points(depth, intrinsic)
    normal = np.zeros(points.shape, dtype=np.float32)
    if depth.shape[0] < 3 or depth.shape[1] < 3:
        return normal

    center_depth = depth[1:-1, 1:-1]
    neighbour_depths = np.stack(
        [
            depth[1:-1, :-2],
            depth[1:-1, 2:],
            depth[:-2, 1:-1],
            depth[2:, 1:-1],
        ],
        axis=-1,
    )
    valid = (center_depth > 0) & np.all(neighbour_depths > 0, axis=-1)
    jump_limit = np.maximum(
        float(depth_jump_abs_m),
        float(depth_jump_rel) * center_depth,
    )
    valid &= np.max(
        np.abs(neighbour_depths - center_depth[..., None]), axis=-1
    ) <= jump_limit

    tangent_x = points[1:-1, 2:] - points[1:-1, :-2]
    tangent_y = points[2:, 1:-1] - points[:-2, 1:-1]
    local_normal = np.cross(tangent_x, tangent_y)
    magnitude = np.linalg.norm(local_normal, axis=-1)
    valid &= np.isfinite(magnitude) & (magnitude > 1e-10)
    local_normal /= np.clip(magnitude[..., None], 1e-12, None)

    # Keep a deterministic "away from camera" orientation.
    rays = points[1:-1, 1:-1]
    flip = np.sum(local_normal * rays, axis=-1) < 0
    local_normal[flip] *= -1
    local_normal[~valid] = 0
    normal[1:-1, 1:-1] = local_normal.astype(np.float32)
    return normal


def sample_world_surfaces(
    depth,
    intrinsic,
    pose_c2w,
    *,
    stride=4,
    max_points=2048,
    depth_jump_abs_m=0.05,
    depth_jump_rel=0.03,
    rng=None,
    return_pixels=False,
):
    """Subsample valid source world points and matching world-space normals."""
    depth = np.asarray(depth, dtype=np.float64)
    intrinsic = np.asarray(intrinsic, dtype=np.float64)
    pose_c2w = np.asarray(pose_c2w, dtype=np.float64)
    normals_camera = depth_to_camera_normals(
        depth,
        intrinsic,
        depth_jump_abs_m=depth_jump_abs_m,
        depth_jump_rel=depth_jump_rel,
    )
    height, width = depth.shape
    yy, xx = np.mgrid[0:height:stride, 0:width:stride]
    yy = yy.reshape(-1)
    xx = xx.reshape(-1)
    z = depth[yy, xx]
    normals = normals_camera[yy, xx].astype(np.float64)
    valid = (
        (z > 0)
        & np.isfinite(z)
        & (np.linalg.norm(normals, axis=1) > 0.5)
    )
    yy, xx, z, normals = yy[valid], xx[valid], z[valid], normals[valid]
    points_camera = np.stack(
        [
            (xx - intrinsic[0, 2]) / intrinsic[0, 0] * z,
            (yy - intrinsic[1, 2]) / intrinsic[1, 1] * z,
            z,
        ],
        axis=1,
    )
    if len(points_camera) > max_points:
        if rng is None:
            rng = np.random.default_rng(0)
        keep = rng.choice(len(points_camera), size=max_points, replace=False)
        points_camera = points_camera[keep]
        normals = normals[keep]
        yy = yy[keep]
        xx = xx[keep]
    points_world = (
        points_camera @ pose_c2w[:3, :3].T + pose_c2w[:3, 3][None]
    )
    normals_world = normals @ pose_c2w[:3, :3].T
    normals_world /= np.clip(
        np.linalg.norm(normals_world, axis=1, keepdims=True), 1e-12, None
    )
    output = (
        points_world.astype(np.float32),
        normals_world.astype(np.float32),
    )
    if return_pixels:
        return output + (
            np.stack([yy, xx], axis=1).astype(np.int32),
        )
    return output


def surface_covis_directed(
    source_points_world,
    source_normals_world,
    target_intrinsic,
    target_pose_c2w,
    target_depth,
    target_normals_camera,
    *,
    point_tolerance_m=0.05,
    plane_tolerance_m=0.03,
    normal_cosine_min=0.75,
    source_pixels_yx=None,
    source_rgb=None,
    source_texture=None,
    target_rgb=None,
    target_texture=None,
    color_l1_threshold=40.0,
    texture_std_min=4.0,
    return_details=False,
    return_mask=False,
):
    """Fraction of source surface samples matching the same target surface.

    The target depth point is reconstructed at the nearest projected pixel.
    A match must pass:

    1. valid in-image target depth and target normal;
    2. world-normal agreement;
    3. source point to target tangent-plane distance; and
    4. target point to source tangent-plane distance.

    Requiring both tangent-plane distances avoids accepting a nearby parallel
    sheet, while normal agreement rejects opposite or perpendicular wall faces.
    """
    source_points_world = np.asarray(source_points_world, dtype=np.float64)
    source_normals_world = np.asarray(source_normals_world, dtype=np.float64)
    target_intrinsic = np.asarray(target_intrinsic, dtype=np.float64)
    target_pose_c2w = np.asarray(target_pose_c2w, dtype=np.float64)
    target_depth = np.asarray(target_depth, dtype=np.float64)
    target_normals_camera = np.asarray(
        target_normals_camera, dtype=np.float64
    )
    if len(source_points_world) == 0:
        details = {
            "geometric_score": 0.0,
            "photometric_inlier_ratio": 0.0,
            "appearance_score": 0.0,
            "geometric_count": 0,
            "appearance_count": 0,
            "source_count": 0,
        }
        if return_mask and return_details:
            return details, np.zeros(target_depth.shape, dtype=np.uint8)
        if return_details:
            return details
        if return_mask:
            return 0.0, np.zeros(target_depth.shape, dtype=np.uint8)
        return 0.0

    rotation = target_pose_c2w[:3, :3]
    translation = target_pose_c2w[:3, 3]
    source_points_camera = (
        source_points_world - translation[None]
    ) @ rotation
    source_normals_camera = source_normals_world @ rotation
    z = source_points_camera[:, 2]
    u = (
        target_intrinsic[0, 0]
        * source_points_camera[:, 0]
        / np.clip(z, 1e-9, None)
        + target_intrinsic[0, 2]
    )
    v = (
        target_intrinsic[1, 1]
        * source_points_camera[:, 1]
        / np.clip(z, 1e-9, None)
        + target_intrinsic[1, 2]
    )
    ui = np.rint(u).astype(np.int64)
    vi = np.rint(v).astype(np.int64)
    height, width = target_depth.shape
    inside = (
        (z > 1e-3)
        & (ui >= 0)
        & (ui < width)
        & (vi >= 0)
        & (vi < height)
    )
    ui_safe = np.clip(ui, 0, width - 1)
    vi_safe = np.clip(vi, 0, height - 1)
    target_z = target_depth[vi_safe, ui_safe]
    target_normal = target_normals_camera[vi_safe, ui_safe]
    target_normal_magnitude = np.linalg.norm(target_normal, axis=1)
    valid_target = (
        inside
        & (target_z > 0)
        & np.isfinite(target_z)
        & (target_normal_magnitude > 0.5)
    )

    # Reconstruct the target point along the exact projected sub-pixel ray,
    # using the sampled target depth.  This removes integer-pixel lateral
    # quantisation from the point-distance test.
    target_points_camera = np.stack(
        [
            (
                (u - target_intrinsic[0, 2])
                / target_intrinsic[0, 0]
                * target_z
            ),
            (
                (v - target_intrinsic[1, 2])
                / target_intrinsic[1, 1]
                * target_z
            ),
            target_z,
        ],
        axis=1,
    )
    delta = source_points_camera - target_points_camera
    point_distance = np.linalg.norm(delta, axis=1)
    normal_agreement = np.sum(
        source_normals_camera * target_normal, axis=1
    )
    target_plane_distance = np.abs(
        np.sum(delta * target_normal, axis=1)
    )
    source_plane_distance = np.abs(
        np.sum(delta * source_normals_camera, axis=1)
    )
    consistent = (
        valid_target
        & (normal_agreement >= float(normal_cosine_min))
        & (point_distance <= float(point_tolerance_m))
        & (target_plane_distance <= float(plane_tolerance_m))
        & (source_plane_distance <= float(plane_tolerance_m))
    )
    score = float(consistent.sum()) / float(len(source_points_world))

    details = {
        "geometric_score": score,
        "photometric_inlier_ratio": 0.0,
        "appearance_score": 0.0,
        "geometric_count": int(consistent.sum()),
        "appearance_count": 0,
        "source_count": int(len(source_points_world)),
    }
    appearance_consistent = consistent
    appearance_inputs = (
        source_pixels_yx is not None
        and source_rgb is not None
        and source_texture is not None
        and target_rgb is not None
        and target_texture is not None
    )
    if appearance_inputs and consistent.any():
        source_pixels_yx = np.asarray(source_pixels_yx, dtype=np.int64)
        source_color = np.asarray(source_rgb, dtype=np.float32)[
            source_pixels_yx[:, 0], source_pixels_yx[:, 1]
        ]
        target_color = bilinear_sample(
            np.asarray(target_rgb, dtype=np.float32), u, v
        )
        color_l1 = np.mean(
            np.abs(source_color - target_color), axis=1
        )
        source_texture_value = np.asarray(source_texture, dtype=np.float32)[
            source_pixels_yx[:, 0], source_pixels_yx[:, 1]
        ]
        target_texture_value = bilinear_sample(
            np.asarray(target_texture, dtype=np.float32), u, v
        )
        photometric = color_l1 <= float(color_l1_threshold)
        textured = (
            source_texture_value >= float(texture_std_min)
        ) & (
            target_texture_value >= float(texture_std_min)
        )
        appearance_consistent = consistent & photometric & textured
        geometric_count = int(consistent.sum())
        appearance_count = int(appearance_consistent.sum())
        details.update(
            photometric_inlier_ratio=float(
                (consistent & photometric).sum()
            ) / float(geometric_count),
            appearance_score=float(appearance_count)
            / float(len(source_points_world)),
            appearance_count=appearance_count,
        )

    if not return_mask and not return_details:
        return score
    mask = np.zeros(target_depth.shape, dtype=np.uint8)
    mask[vi_safe[appearance_consistent], ui_safe[appearance_consistent]] = 255
    if return_mask and return_details:
        return details, mask
    if return_details:
        return details
    return score, mask
