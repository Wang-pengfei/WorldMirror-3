from collections import OrderedDict
from functools import lru_cache

import torch
import torch.nn.functional as F
from .container import BaseLoss
from wm_common.utils.camera import (
    camera_params_to_vector,
    closed_form_inverse_se3,
    camera_vector_to_pose_matrix,
    convert_camera_pose_vector,
    validate_camera_pose_convention,
)


# Minimum quaternion norm threshold.  Frames whose predicted quaternion
# has a norm below this value are considered degenerate and will be
# skipped in the relative pose loss (their c2w matrices are unreliable).
_QUAT_NORM_MIN = 1e-4


def vector_pseudo_huber_loss(residual, delta):
    """Return pseudo-Huber loss of an L2 vector residual.

    ``residual`` is reduced only over its last (vector-coordinate) dimension.
    The numerically stable form below is equivalent to

        delta**2 * (sqrt(1 + ||residual||_2**2 / delta**2) - 1).

    Its gradient magnitude approaches ``delta`` for large residuals, unlike L1
    whose gradient magnitude remains one. Half/bfloat inputs are promoted to
    float32 so small residuals do not disappear in the subtraction near zero.
    """
    if delta <= 0:
        raise ValueError(f"delta must be positive, got {delta}")
    compute_dtype = (
        torch.float32
        if residual.dtype in (torch.float16, torch.bfloat16)
        else residual.dtype
    )
    residual = residual.to(compute_dtype)
    residual_norm = torch.linalg.vector_norm(residual, dim=-1)
    delta_t = residual_norm.new_tensor(float(delta))
    return delta_t * (
        torch.sqrt(residual_norm.square() + delta_t.square()) - delta_t
    )


def apply_log1p_loss_cap(loss, cap):
    """Softly compress a non-negative loss while preserving its ordering.

    ``cap * log1p(loss / cap)`` is linear near zero, grows logarithmically for
    large values, and multiplies the incoming gradient by
    ``1 / (1 + loss / cap)``. Thus it suppresses both exceptional loss values
    and their gradients without the zero-gradient plateau of a hard clamp.
    """
    if cap <= 0:
        raise ValueError(f"cap must be positive, got {cap}")
    cap_t = loss.new_tensor(float(cap))
    return cap_t * torch.log1p(loss.clamp_min(0) / cap_t)


def deterministic_lower_median(values, dim=-1):
    """Return the lower median using deterministic sort semantics."""
    if values.shape[dim] == 0:
        raise ValueError("median requires at least one value")
    sorted_values = values.sort(dim=dim).values
    median_index = (values.shape[dim] - 1) // 2
    return sorted_values.select(dim, median_index)


def vec9_to_c2w_4x4(camera_params, image_hw, convention="w2c"):
    """Decode a 9-dim camera vector into a c2w 4x4 matrix.

    Args:
        camera_params: (..., 9) predicted camera params.
        image_hw: (H, W).
        convention: Convention of ``camera_params`` (``"w2c"`` or
            ``"c2w"``).

    Returns:
        c2w: (..., 4, 4) camera-to-world matrices.
        valid_quat_mask: (...,) bool tensor, True where the quaternion norm
            is large enough to produce a reliable rotation matrix.
    """
    del image_hw  # pose decoding does not depend on image resolution
    convention = validate_camera_pose_convention(convention)
    leading = camera_params.shape[:-1]
    flat = camera_params.reshape(-1, camera_params.shape[-1])

    # Check quaternion validity *before* decoding.
    quat_norm = flat[..., 3:7].norm(dim=-1)  # (N,)
    valid_quat_mask = quat_norm >= _QUAT_NORM_MIN  # (N,)

    pose_4x4 = camera_vector_to_pose_matrix(flat)
    c2w_4x4 = (
        pose_4x4
        if convention == "c2w"
        else closed_form_inverse_se3(pose_4x4)
    )
    return c2w_4x4.reshape(*leading, 4, 4), valid_quat_mask.reshape(*leading)


def pairwise_relative_poses(poses, pair_indices=None):
    """Compute all-pairs relative poses from c2w matrices.

    rel_{ij} = w2c_i @ c2w_j  (i != j), consistent with loss.py CameraLoss.

    Args:
        poses: (B, S, 4, 4) c2w matrices.

    Args:
        poses: (B, S, 4, 4) c2w matrices.
        pair_indices: Optional ``(source_indices, target_indices)``. When
            provided, compute only those pairs instead of materializing the
            full ``S x S`` matrix. This is important for forward-only/windowed
            supervision, where the discarded pairs can otherwise dominate the
            camera-loss runtime.

    Returns:
        rel_t: (B, P, 3) relative translations.
        rel_R: (B, P, 3, 3) relative rotations.
    """
    B, S = poses.shape[:2]
    w2c = closed_form_inverse_se3(poses.reshape(-1, 4, 4)).reshape(B, S, 4, 4)
    if pair_indices is not None:
        source_indices, target_indices = pair_indices
        rel = torch.matmul(
            w2c.index_select(1, source_indices),
            poses.index_select(1, target_indices),
        )
        return rel[..., :3, 3], rel[..., :3, :3]

    w2c_exp = w2c.unsqueeze(2)    # (B, S, 1, 4, 4)
    c2w_exp = poses.unsqueeze(1)  # (B, 1, S, 4, 4)
    rel_all = torch.matmul(w2c_exp, c2w_exp)  # (B, S, S, 4, 4)

    mask = ~torch.eye(S, dtype=torch.bool, device=poses.device)  # (S, S)
    rel_t = rel_all[..., :3, 3][:, mask]    # (B, S*(S-1), 3)
    rel_R = rel_all[..., :3, :3][:, mask]   # (B, S*(S-1), 3, 3)
    return rel_t, rel_R


@lru_cache(maxsize=256)
def _relative_pair_indices_cpu(
    num_frames,
    window_size,
    pair_direction,
):
    """Build immutable CPU pair geometry shared by repeated train steps."""
    frame_ids = torch.arange(int(num_frames))
    source = frame_ids[:, None].expand(-1, int(num_frames))
    target = frame_ids[None, :].expand(int(num_frames), -1)
    gap = target - source
    selected = gap != 0
    if pair_direction == "forward":
        selected &= gap > 0
    elif pair_direction != "all":
        raise ValueError(
            "pair_direction must be 'all' or 'forward', got "
            f"{pair_direction!r}"
        )
    if int(window_size) > 0:
        selected &= gap.abs() <= int(window_size)
    return source[selected], target[selected], gap[selected]


_RELATIVE_PAIR_DEVICE_CACHE = OrderedDict()
_RELATIVE_PAIR_DEVICE_CACHE_MAX = 32


def relative_pair_indices(
    num_frames,
    *,
    window_size=0,
    pair_direction="all",
    device=None,
):
    """Return source/target indices for the configured relative-pose pairs."""
    num_frames = int(num_frames)
    window_size = int(window_size)
    pair_direction = str(pair_direction)
    cpu_tensors = _relative_pair_indices_cpu(
        num_frames, window_size, pair_direction
    )
    if device is None:
        return cpu_tensors

    device = torch.device(device)
    if device.type == "cpu":
        return cpu_tensors
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    cache_key = (
        num_frames,
        window_size,
        pair_direction,
        device.type,
        device.index,
    )
    tensors = _RELATIVE_PAIR_DEVICE_CACHE.get(cache_key)
    if tensors is None:
        tensors = tuple(tensor.to(device) for tensor in cpu_tensors)
        _RELATIVE_PAIR_DEVICE_CACHE[cache_key] = tensors
        _RELATIVE_PAIR_DEVICE_CACHE.move_to_end(cache_key)
        while len(_RELATIVE_PAIR_DEVICE_CACHE) > _RELATIVE_PAIR_DEVICE_CACHE_MAX:
            _RELATIVE_PAIR_DEVICE_CACHE.popitem(last=False)
    else:
        _RELATIVE_PAIR_DEVICE_CACHE.move_to_end(cache_key)
    return tensors


def relative_pair_window_mask(num_frames, window_size, device=None):
    """Return the flattened off-diagonal mask for a temporal pair window.

    ``window_size <= 0`` preserves the historical all-pairs behavior.
    Otherwise only directed pairs with ``|i-j| <= window_size`` are enabled.
    The flattened ordering matches :func:`pairwise_relative_poses`.
    """
    frame_ids = torch.arange(int(num_frames), device=device)
    off_diagonal = ~torch.eye(
        int(num_frames), dtype=torch.bool, device=device
    )
    if int(window_size) <= 0:
        return torch.ones(
            int(num_frames) * max(int(num_frames) - 1, 0),
            dtype=torch.bool,
            device=device,
        )
    local_pair = (
        (frame_ids[:, None] - frame_ids[None, :]).abs() <= int(window_size)
    )
    return local_pair[off_diagonal]


def rot_angular_error(R_pred, R_gt):
    """Stable SO(3) angular error without a small-angle dead zone.

    For ``R = R_pred.T @ R_gt``, use

    ``angle = atan2(0.5 * ||vee(R - R.T)||, 0.5 * (trace(R) - 1))``.

    Unlike ``acos(clamp(cosine, -1 + eps, 1 - eps))``, this returns exactly
    zero for identical rotations and preserves gradients for arbitrarily small
    non-zero angles. It also remains well-conditioned near pi, where acos has
    an unbounded derivative with respect to its cosine input.

    Args:
        R_pred: (..., 3, 3) predicted rotation.
        R_gt:   (..., 3, 3) ground-truth rotation.

    Returns:
        err: (...,) angular error in radians ∈ [0, π].
    """
    residual = torch.matmul(R_pred.transpose(-2, -1), R_gt)
    trace = torch.diagonal(residual, dim1=-2, dim2=-1).sum(-1)
    cosine = (trace - 1.0) / 2.0
    skew_vector = torch.stack(
        [
            residual[..., 2, 1] - residual[..., 1, 2],
            residual[..., 0, 2] - residual[..., 2, 0],
            residual[..., 1, 0] - residual[..., 0, 1],
        ],
        dim=-1,
    )
    sine = 0.5 * torch.linalg.vector_norm(skew_vector, dim=-1)

    # Valid rotation matrices naturally produce sine in [0, 1] and cosine in
    # [-1, 1]. Keep malformed/non-finite inputs from leaking NaNs while avoiding
    # any epsilon floor that would recreate a dead zone around zero.
    sine = torch.nan_to_num(sine, nan=0.0, posinf=1.0, neginf=0.0).clamp(
        min=0.0, max=1.0
    )
    cosine = torch.nan_to_num(
        cosine, nan=0.0, posinf=1.0, neginf=-1.0
    ).clamp(min=-1.0, max=1.0)
    return torch.atan2(sine, cosine)


# ---------------------------------------------------------------------------
# CameraLoss
# ---------------------------------------------------------------------------

class CameraLoss(BaseLoss):
    """Camera pose loss combining absolute pose loss and optional relative pose loss.

    Absolute pose loss supervises the 9-dim camera parameter vector (translation,
    rotation quaternion, focal length) with L1 loss.

    Relative pose loss supervises all pairwise relative transformations between
    frames with Huber loss (translation) and angular error (rotation), following
    the same formulation as loss.py CameraLoss.

    Note: extra_camera_params (intermediate layer predictions) participate in
    both the absolute pose loss and, when enable_rel_pose=True, the relative
    pose loss.  The combined per-layer loss is averaged and scaled by
    extra_cam_weight.

    Args:
        weight_T: Weight for absolute translation loss.
        weight_R: Weight for absolute rotation quaternion loss.
        weight_fl: Weight for absolute focal length loss.
        ignore_datasets: List of dataset names to skip.
        convention: Native convention of the predicted camera vector and the
            absolute-pose supervision target (``'w2c'`` or ``'c2w'``).
        extra_cam_weight: Weight applied to the extra camera params loss.
        enable_rel_pose: Whether to compute relative pose loss.
        weight_rel_trans: Weight for relative translation loss.
        weight_rel_rot: Weight for relative rotation angular error loss.
        huber_delta: Delta for Huber loss on relative translation.
        abs_trans_loss_type: Absolute translation loss. ``'l1'`` preserves the
            historical per-coordinate L1 behavior; ``'vector_pseudo_huber'``
            applies pseudo-Huber to each frame's 3D translation-error norm.
        abs_trans_delta: Delta for vector pseudo-Huber absolute translation.
        abs_trans_cap_mode: Optional per-frame robust-loss compression.
            ``'none'`` disables it and ``'log1p'`` applies
            ``cap * log1p(loss / cap)``.
        abs_trans_cap: Positive scale for ``abs_trans_cap_mode='log1p'``.
        rel_pose_scale_mode: How to estimate a per-batch scalar scale to
            align pred relative translations to GT before computing the
            Huber loss.  Options:
                'none'            -> no scale alignment (default, original behaviour).
                'cam_dist_l2'     -> closed-form L2 on pairwise camera distances
                                     (equivalent to `||pred_rel_t||` ratios), with
                                     median-of-ratios sanity fallback.
                'cam_dist_median' -> median of pairwise distance ratios (most robust
                                     when S is very small, e.g. 2).
            The estimated scale is computed under ``torch.no_grad()`` and
            multiplied onto ``pred_rel_t`` only; rotation loss is unaffected.
        rel_pose_scale_min: Lower clamp bound for estimated scalar scale.
        rel_pose_scale_max: Upper clamp bound for estimated scalar scale.
        rel_pose_min_baseline: Pairs with ``max(||pred_rel_t||) < this`` are
            considered degenerate (pred cameras nearly coincident); such batches
            are excluded from the relative pose loss.
        rel_pose_window_size: Maximum temporal distance ``|i-j|`` included in
            relative-pose supervision. ``0`` keeps the historical all-pairs
            behavior.
        rel_pose_adjacent_weight: Positive fixed gap-1 multiplier, or
            ``"auto"``/``"direct_equivalent"``. Auto mode computes, for each
            batch item after validity/direction/window masking,
            ``1 + num_valid_pairs / num_valid_adjacent_pairs``. This preserves
            the adjacent-vs-other pair gradient ratio of the historical
            ``mean(all pairs) + mean(adjacent pairs)`` two-loss formulation
            without maintaining a duplicate direct-adjacent loss.
    """

    def __init__(
        self,
        weight_T=1.0,
        weight_R=1.0,
        weight_fl=0.5,
        ignore_datasets=None,
        convention="w2c",
        extra_cam_weight=0.5,
        enable_rel_pose=False,
        weight_rel_trans=10.0,
        weight_rel_rot=0.1,
        huber_delta=0.1,
        abs_trans_loss_type="l1",
        abs_trans_delta=0.2,
        abs_trans_cap_mode="none",
        abs_trans_cap=1.0,
        rel_pose_scale_mode="none",
        rel_pose_scale_min=0.1,
        rel_pose_scale_max=10.0,
        rel_pose_min_baseline=1e-3,
        rel_pose_window_size=0,
        rel_pose_pair_direction="all",
        rel_pose_gap_gamma=0.0,
        rel_pose_adjacent_weight=1.0,
    ):
        super().__init__()
        convention = validate_camera_pose_convention(convention)
        if rel_pose_scale_mode not in ("none", "cam_dist_l2", "cam_dist_median"):
            raise ValueError(
                "rel_pose_scale_mode must be one of "
                f"'none'/'cam_dist_l2'/'cam_dist_median', got '{rel_pose_scale_mode}'"
            )
        if abs_trans_loss_type not in ("l1", "vector_pseudo_huber"):
            raise ValueError(
                "abs_trans_loss_type must be 'l1' or "
                f"'vector_pseudo_huber', got {abs_trans_loss_type!r}"
            )
        if abs_trans_delta <= 0:
            raise ValueError(
                f"abs_trans_delta must be positive, got {abs_trans_delta}"
            )
        if abs_trans_cap_mode not in ("none", "log1p"):
            raise ValueError(
                "abs_trans_cap_mode must be 'none' or 'log1p', got "
                f"{abs_trans_cap_mode!r}"
            )
        if abs_trans_cap <= 0:
            raise ValueError(
                f"abs_trans_cap must be positive, got {abs_trans_cap}"
            )
        self.weight_T = weight_T
        self.weight_R = weight_R
        self.weight_fl = weight_fl
        if isinstance(ignore_datasets, str):
            ignore_datasets = [ignore_datasets]
        self.ignore_datasets = list(ignore_datasets or [])
        self.convention = convention
        self.extra_cam_weight = extra_cam_weight
        self.enable_rel_pose = enable_rel_pose
        self.weight_rel_trans = weight_rel_trans
        self.weight_rel_rot = weight_rel_rot
        self.huber_delta = huber_delta
        self.abs_trans_loss_type = abs_trans_loss_type
        self.abs_trans_delta = abs_trans_delta
        self.abs_trans_cap_mode = abs_trans_cap_mode
        self.abs_trans_cap = abs_trans_cap
        self.rel_pose_scale_mode = rel_pose_scale_mode
        self.rel_pose_scale_min = rel_pose_scale_min
        self.rel_pose_scale_max = rel_pose_scale_max
        self.rel_pose_min_baseline = rel_pose_min_baseline
        self.rel_pose_window_size = int(rel_pose_window_size)
        if self.rel_pose_window_size < 0:
            raise ValueError("rel_pose_window_size must be >= 0")
        if rel_pose_pair_direction not in ("all", "forward"):
            raise ValueError(
                "rel_pose_pair_direction must be 'all' or 'forward', got "
                f"{rel_pose_pair_direction!r}"
            )
        if rel_pose_gap_gamma < 0:
            raise ValueError("rel_pose_gap_gamma must be >= 0")
        if isinstance(rel_pose_adjacent_weight, str):
            rel_pose_adjacent_weight = rel_pose_adjacent_weight.lower()
            if rel_pose_adjacent_weight not in (
                "auto",
                "direct_equivalent",
            ):
                raise ValueError(
                    "string rel_pose_adjacent_weight must be 'auto' or "
                    f"'direct_equivalent', got {rel_pose_adjacent_weight!r}"
                )
            self.rel_pose_adjacent_weight_mode = "auto"
            self.rel_pose_adjacent_weight = None
        else:
            if rel_pose_adjacent_weight <= 0:
                raise ValueError("rel_pose_adjacent_weight must be positive")
            self.rel_pose_adjacent_weight_mode = "fixed"
            self.rel_pose_adjacent_weight = float(rel_pose_adjacent_weight)
        self.rel_pose_pair_direction = str(rel_pose_pair_direction)
        self.rel_pose_gap_gamma = float(rel_pose_gap_gamma)
    # ------------------------------------------------------------------
    # Static helpers
    # ------------------------------------------------------------------

    @staticmethod
    def convert_pred_w2c_to_c2w(pred_camera_params, image_hw):
        """Convert predicted camera params from w2c convention to c2w convention.

        Args:
            pred_camera_params: Predicted camera params in w2c convention [..., 9].
            image_hw: Tuple (H, W) of the image resolution.

        Returns:
            pred_camera_params in c2w convention [..., 9].
        """
        del image_hw
        return convert_camera_pose_vector(
            pred_camera_params, src_convention="w2c", dst_convention="c2w"
        )

    # ------------------------------------------------------------------
    # Private loss components
    # ------------------------------------------------------------------

    def _compute_abs_pose_loss(
        self,
        pred_camera_params,
        gt_camera_params,
        pose_weight,
        fov_weight,
        pose_valid_cnt,
        fov_valid_cnt,
    ):
        """Compute absolute pose and FOV losses with independent frame masks.

        Args:
            pred_camera_params: (B, S, 9) predicted camera params.
            gt_camera_params:   (B, S, 9) ground-truth camera params.
            pose_weight:        (B, S) valid-frame weight for translation/rotation.
            fov_weight:         (B, S) valid-intrinsics weight for FOV.
            pose_valid_cnt:     scalar number of entries enabled by pose_weight.
            fov_valid_cnt:      scalar number of entries enabled by fov_weight.

        Returns:
            loss_T, loss_R, loss_FL: scalar tensors.
        """
        safe_pred = torch.where(
            torch.isfinite(pred_camera_params),
            pred_camera_params,
            gt_camera_params.detach(),
        )
        trans_residual = safe_pred[..., :3] - gt_camera_params[..., :3]
        if self.abs_trans_loss_type == "l1":
            loss_T = trans_residual.abs().clamp(max=100).mean(dim=-1)
        else:
            loss_T = vector_pseudo_huber_loss(
                trans_residual, self.abs_trans_delta
            )
            if self.abs_trans_cap_mode == "log1p":
                loss_T = apply_log1p_loss_cap(loss_T, self.abs_trans_cap)
        loss_R  = (safe_pred[..., 3:7] - gt_camera_params[..., 3:7]).abs()
        loss_FL = (safe_pred[..., 7:]  - gt_camera_params[..., 7:]).abs()

        loss_T  *= pose_weight
        loss_R  *= pose_weight[:, :, None]
        loss_FL *= fov_weight[:, :, None]

        loss_T  = loss_T.sum()               / pose_valid_cnt
        loss_R  = loss_R.mean(dim=-1).sum()  / pose_valid_cnt
        loss_FL = loss_FL.mean(dim=-1).sum() / fov_valid_cnt

        return loss_T, loss_R, loss_FL

    def _compute_rel_pose_loss(
        self,
        pred_c2w,
        gt_c2w,
        pair_weight,
        rot_pair_weight=None,
        pair_indices=None,
        gt_relative_poses=None,
    ):
        """Compute pairwise relative pose loss (Huber on translation + angular error on rotation).

        When ``self.rel_pose_scale_mode != 'none'``, a per-batch scalar scale
        ``s`` is estimated (under ``torch.no_grad()``) from pairwise camera
        distances and applied to ``pred_rel_t`` before the Huber loss, so
        that the loss does not fight over absolute scale (it is already
        supervised by the absolute ``loss_T``).  This mirrors how Pi3's
        ``CameraLoss`` reuses the scale solved inside ``PointLoss``, but
        here the scale is derived from the cameras themselves (since our
        ``PointLoss`` does not expose such a scale).

        Args:
            pred_c2w:  (B, S, 4, 4) predicted c2w matrices.
            gt_c2w:    (B, S, 4, 4) ground-truth c2w matrices.
            pair_weight: (B, P) weight for each selected frame pair.

        Returns:
            trans_loss, rot_loss: scalar tensors.
        """
        B, S = pred_c2w.shape[0], pred_c2w.shape[1]
        if rot_pair_weight is None:
            rot_pair_weight = pair_weight

        # Need at least 2 frames to form a relative pose pair.
        if S < 2:
            zero = pred_c2w.sum() * 0
            return zero, zero

        # Safety guard: keep non-finite poses out of geometry kernels and mask
        # every pair touching the affected frame.
        finite_frame = (
            torch.isfinite(pred_c2w).all(dim=(-1, -2))
            & torch.isfinite(gt_c2w).all(dim=(-1, -2))
        )
        # Apply the safety mask unconditionally. A Python ``if tensor.all()``
        # would synchronize the CUDA stream once for every primary/extra
        # camera prediction, which made the synchronization appear inside
        # ``loss_ms`` even when all poses were finite.
        identity = torch.eye(
            4, device=pred_c2w.device, dtype=pred_c2w.dtype
        )
        pred_c2w = torch.where(
            finite_frame[..., None, None], pred_c2w, identity
        )
        gt_c2w = torch.where(
            finite_frame[..., None, None], gt_c2w, identity
        )
        if pair_indices is None:
            pair_finite = finite_frame.unsqueeze(2) & finite_frame.unsqueeze(1)
            off_diagonal = ~torch.eye(
                S, dtype=torch.bool, device=pred_c2w.device
            )
            pair_finite = pair_finite[:, off_diagonal]
        else:
            source_indices, target_indices = pair_indices
            pair_finite = (
                finite_frame.index_select(1, source_indices)
                & finite_frame.index_select(1, target_indices)
            )
        pair_weight = pair_weight * pair_finite.to(pair_weight.dtype)
        rot_pair_weight = rot_pair_weight * pair_finite.to(
            rot_pair_weight.dtype
        )

        pred_rel_t, pred_rel_R = pairwise_relative_poses(
            pred_c2w, pair_indices=pair_indices
        )
        if gt_relative_poses is None:
            gt_rel_t, gt_rel_R = pairwise_relative_poses(
                gt_c2w, pair_indices=pair_indices
            )
        else:
            gt_rel_t, gt_rel_R = gt_relative_poses

        # ---- Optional: align pred_rel_t to gt_rel_t by a per-batch scalar scale ----
        # Equivalent to scaling ``pred_c2w[..., :3, 3]`` by ``s`` (rotation is
        # not modified, so the rotation loss is unaffected by design).
        if self.rel_pose_scale_mode != "none":
            with torch.no_grad():
                eps = 1e-6
                pn = pred_rel_t.norm(dim=-1).clamp_min(eps)   # (B, P)
                gn = gt_rel_t.norm(dim=-1).clamp_min(eps)     # (B, P)
                valid_pair = pair_weight > 0
                pair_weight_f = valid_pair.to(pn.dtype)
                ratio_values = torch.where(valid_pair, gn / pn, torch.full_like(pn, float("inf")))

                # Primary estimator
                if self.rel_pose_scale_mode == "cam_dist_l2":
                    s = (pn * gn * pair_weight_f).sum(dim=-1) / (
                        pn.square() * pair_weight_f
                    ).sum(dim=-1).clamp_min(eps)
                else:  # 'cam_dist_median'
                    sorted_ratios = ratio_values.sort(dim=-1).values
                    median_index = ((valid_pair.sum(dim=-1) - 1) // 2).clamp_min(0)
                    s = sorted_ratios.gather(1, median_index[:, None]).squeeze(1)

                # Sanity fallback via median-of-ratios: if L2 solution deviates
                # wildly (e.g. due to a single huge outlier pair), use median.
                if self.rel_pose_scale_mode == "cam_dist_l2":
                    sorted_ratios = ratio_values.sort(dim=-1).values
                    median_index = ((valid_pair.sum(dim=-1) - 1) // 2).clamp_min(0)
                    s_med = sorted_ratios.gather(1, median_index[:, None]).squeeze(1)
                    ratio = s / s_med.clamp_min(eps)
                    bad_s = (ratio > 5.0) | (ratio < 0.2) | ~torch.isfinite(s)
                    s = torch.where(bad_s, s_med, s)

                # Replace any remaining non-finite / non-positive with 1.0
                s = torch.where(torch.isfinite(s) & (s > 0), s,
                                torch.ones_like(s))
                s = s.clamp(self.rel_pose_scale_min, self.rel_pose_scale_max)

                # Preserve rotation supervision for coincident individual pairs;
                # drop a batch only when none of its valid pairs has a usable
                # predicted and GT baseline.
                pred_baseline = torch.where(valid_pair, pn, torch.zeros_like(pn))
                gt_baseline = torch.where(valid_pair, gn, torch.zeros_like(gn))
                degenerate_batch = (
                    (pred_baseline.max(dim=-1).values < self.rel_pose_min_baseline)
                    | (gt_baseline.max(dim=-1).values < self.rel_pose_min_baseline)
                )
                pair_weight = pair_weight * (~degenerate_batch).to(
                    pair_weight.dtype
                )[:, None]
                rot_pair_weight = rot_pair_weight * (~degenerate_batch).to(
                    rot_pair_weight.dtype
                )[:, None]

            pred_rel_t = pred_rel_t * s.view(B, 1, 1)

        # Translation: Huber loss
        trans_loss = F.huber_loss(
            pred_rel_t, gt_rel_t, reduction='none', delta=self.huber_delta
        ).mean(dim=-1)  # (B, P)
        # ``check_and_fix_inf_nan`` performs Python branching on CUDA
        # ``any()`` results and therefore forces two device synchronizations.
        # The device-only form below has the same replacement/clamp semantics
        # on the normal path without stalling the training stream.
        trans_loss = torch.nan_to_num(
            trans_loss, nan=0.0, posinf=100.0, neginf=-100.0
        ).clamp(min=-100.0, max=100.0)
        trans_loss = (trans_loss * pair_weight).sum() / pair_weight.sum().clamp_min(1.0)

        # Rotation: angular error
        rot_err = rot_angular_error(
            pred_rel_R.reshape(-1, 3, 3),
            gt_rel_R.reshape(-1, 3, 3),
        )  # (B*P,)
        rot_err = rot_err.reshape(B, -1)                    # (B, P)
        rot_err = torch.nan_to_num(
            rot_err, nan=0.0, posinf=100.0, neginf=-100.0
        ).clamp(min=-100.0, max=100.0)
        rot_loss = (rot_err * rot_pair_weight).sum() / (
            rot_pair_weight.sum().clamp_min(1.0)
        )

        return trans_loss, rot_loss

    def compute_loss(self, preds, gts, *, step=None, dp_group=None):
        if preds.get('camera_params') is None:
            return gts['img'].new_zeros(()), {}

        dataset_name = gts['dataset']
        B, S, _, H, W = gts['img'].shape
        if S == 0:
            return preds['camera_params'].sum() * 0.0, {}

        gt_extrinsics_c2w = gts['camera_poses']  # c2w (B, S, 4, 4)
        gt_intrinsics     = gts['camera_intrs']

        pred_camera_params = preds['camera_params']  # native convention, (B,S,9)

        # --- Per-frame intrinsics validity ---
        # Invalid intrinsics only disable FOV supervision for that frame. Absolute
        # and relative pose supervision do not mathematically depend on fx/fy.
        fx = gt_intrinsics[..., 0, 0]
        fy = gt_intrinsics[..., 1, 1]
        fov_u_deg = torch.rad2deg(2.0 * torch.atan(W * 0.5 / fx))
        fov_v_deg = torch.rad2deg(2.0 * torch.atan(H * 0.5 / fy))
        valid_fov = (
            torch.isfinite(fx)
            & (fx > 0)
            & torch.isfinite(fy)
            & (fy > 0)
            & torch.isfinite(fov_u_deg)
            & (fov_u_deg >= 5.0)
            & (fov_u_deg <= 130.0)
            & torch.isfinite(fov_v_deg)
            & (fov_v_deg >= 5.0)
            & (fov_v_deg <= 130.0)
        )

        # Keep invalid intrinsics out of camera_params_to_vector while preserving
        # their pose components. These finite placeholders are masked from loss_FL.
        safe_gt_intrinsics = gt_intrinsics.clone()
        safe_gt_intrinsics[..., 0, 0] = torch.where(
            valid_fov, fx, torch.full_like(fx, W * 0.5)
        )
        safe_gt_intrinsics[..., 1, 1] = torch.where(
            valid_fov, fy, torch.full_like(fy, H * 0.5)
        )

        # --- Align GT and pred to the same convention ---
        if self.convention == "w2c":
            gt_extrinsics = closed_form_inverse_se3(
                gt_extrinsics_c2w.flatten(0, 1)
            ).reshape(B, S, 4, 4)
            gt_camera_params = camera_params_to_vector(
                gt_extrinsics, safe_gt_intrinsics, (H, W)
            )
        else:
            gt_camera_params = camera_params_to_vector(
                gt_extrinsics_c2w, safe_gt_intrinsics, (H, W)
            )

        # --- Per-frame pose/FOV weights (B, S) ---
        pose_weight = torch.ones(
            (B, S), device=gt_extrinsics_c2w.device, dtype=pred_camera_params.dtype
        )
        if isinstance(dataset_name, str):
            batch_dataset_names = [dataset_name] * B
        elif len(dataset_name) == B and all(
            isinstance(name, str) for name in dataset_name
        ):
            batch_dataset_names = dataset_name
        elif (
            len(dataset_name) == 1
            and isinstance(dataset_name[0], (list, tuple))
            and len(dataset_name[0]) == B
            and all(isinstance(name, str) for name in dataset_name[0])
        ):
            # Legacy project collation stores one dataset label per batch item
            # as [1][B], rather than repeating the labels for all S views.
            batch_dataset_names = dataset_name[0]
        elif len(dataset_name) == S and all(len(names) == B for names in dataset_name):
            # Default collation of per-view dictionaries produces [S][B].
            batch_dataset_names = dataset_name[0]
        elif len(dataset_name) == B and all(len(names) == S for names in dataset_name):
            batch_dataset_names = [names[0] for names in dataset_name]
        else:
            raise ValueError(f"Unsupported dataset layout for B={B}, S={S}: {dataset_name}")
        for bi, name in enumerate(batch_dataset_names):
            if name in self.ignore_datasets:
                pose_weight[bi, :] = 0.0

        # Camera supervision requires enough valid geometry in each individual
        # frame. Flatten possible channel dimensions so both [B,S,H,W] and
        # [B,S,C,H,W] masks produce one validity value per frame. A legacy
        # [B,1,H,W] mask is interpreted as one batch-level mask shared by S views.
        point_masks = gts['valid_mask']
        if point_masks.ndim == 5:
            point_masks = point_masks.any(dim=2)
        if point_masks.shape[1] == S:
            valid_frame_mask = point_masks.reshape(B, S, -1).sum(dim=-1) > 100
        elif point_masks.shape[1] == 1:
            valid_frame_mask = (
                point_masks.reshape(B, -1).sum(dim=-1, keepdim=True) > 100
            ).expand(B, S)
        else:
            raise ValueError(
                f"valid_mask must have 1 or {S} views, got shape {point_masks.shape}"
            )
        # Pose-only datasets have no depth pixels; their explicit flag must
        # bypass the geometry gate without enabling invalid GT poses.
        camera_only = gts.get("camera_only")
        if camera_only is not None:
            camera_only = torch.as_tensor(
                camera_only, dtype=torch.bool, device=pose_weight.device
            )
            if camera_only.shape == (B,):
                camera_only = camera_only[:, None]
            camera_only = torch.broadcast_to(camera_only, (B, S))
            finite_pose = torch.isfinite(gt_extrinsics_c2w).all(dim=-1).all(dim=-1)
            valid_frame_mask = torch.where(camera_only, finite_pose, valid_frame_mask)
        pose_weight *= valid_frame_mask.to(pose_weight.dtype)
        fov_weight = pose_weight * valid_fov.to(pose_weight.dtype)

        pose_valid_cnt = (pose_weight > 0).sum().to(pose_weight.dtype).clamp_min(1.0)
        fov_valid_cnt = (fov_weight > 0).sum().to(fov_weight.dtype).clamp_min(1.0)

        # A relative pair is valid only when both endpoint frames are valid.
        frame_valid = pose_weight > 0
        pair_source, pair_target, pair_gap = relative_pair_indices(
            S,
            window_size=self.rel_pose_window_size,
            pair_direction=self.rel_pose_pair_direction,
            device=pose_weight.device,
        )
        pair_indices = (pair_source, pair_target)
        pair_weight = (
            frame_valid.index_select(1, pair_source)
            & frame_valid.index_select(1, pair_target)
        ).to(pose_weight.dtype)
        adjacent_pair = pair_gap.abs() == 1
        valid_pair = pair_weight > 0
        valid_pair_count = valid_pair.sum(dim=-1).to(pair_weight.dtype)
        valid_adjacent_count = (
            valid_pair & adjacent_pair[None]
        ).sum(dim=-1).to(pair_weight.dtype)
        if self.rel_pose_adjacent_weight_mode == "auto":
            # Match the adjacent-vs-non-adjacent *gradient ratio* of
            #
            #   mean(all valid composition pairs) + mean(valid adjacent pairs)
            #
            # without introducing a second loss/reduction. For one batch item,
            # an adjacent pair has coefficient 1/P + 1/A in the two-loss form,
            # while another pair has 1/P, hence the relative multiplier
            #
            #   beta = (1/P + 1/A) / (1/P) = 1 + P/A.
            #
            # P and A are counted after frame-valid, direction and temporal
            # window masks, so this adapts to variable sequence lengths,
            # missing frames and local windows. For a fully valid forward
            # sequence with S <= window, beta = 1 + S/2 (33 for S=64), not S.
            adjacent_weight = torch.where(
                valid_adjacent_count > 0,
                1.0 + valid_pair_count / valid_adjacent_count.clamp_min(1.0),
                torch.ones_like(valid_pair_count),
            )
            adjacent_multiplier = torch.where(
                adjacent_pair[None],
                adjacent_weight[:, None],
                torch.ones_like(pair_weight),
            )
            pair_weight = pair_weight * adjacent_multiplier
        elif self.rel_pose_adjacent_weight != 1.0:
            adjacent_multiplier = torch.where(
                adjacent_pair,
                pair_weight.new_tensor(self.rel_pose_adjacent_weight),
                pair_weight.new_tensor(1.0),
            )
            pair_weight = pair_weight * adjacent_multiplier[None]
            adjacent_weight = pair_weight.new_full(
                (B,), self.rel_pose_adjacent_weight
            )
            adjacent_weight = torch.where(
                valid_pair_count > 0,
                adjacent_weight,
                torch.zeros_like(adjacent_weight),
            )
        else:
            adjacent_weight = (valid_pair_count > 0).to(pair_weight.dtype)
        rot_pair_weight = pair_weight
        if self.rel_pose_gap_gamma > 0:
            gap_weight = pair_gap.abs().to(pose_weight.dtype).pow(
                self.rel_pose_gap_gamma
            )
            structural = pair_weight > 0
            normalizer = (
                (gap_weight[None] * structural).sum(dim=-1)
                / structural.sum(dim=-1).clamp_min(1)
            ).clamp_min(1e-8)
            rot_pair_weight = pair_weight * (
                gap_weight[None] / normalizer[:, None]
            )

        # ---- Absolute pose loss ----
        loss_T, loss_R, loss_FL = self._compute_abs_pose_loss(
            pred_camera_params,
            gt_camera_params,
            pose_weight,
            fov_weight,
            pose_valid_cnt,
            fov_valid_cnt,
        )
        loss_dict = {
            "loss_T":  loss_T,
            "loss_R":  loss_R,
            "loss_FL": loss_FL,
        }
        gt_relative_poses = None
        if self.enable_rel_pose:
            loss_dict["rel_pose_adjacent_weight_effective"] = (
                adjacent_weight.mean().detach()
            )
        loss = loss_T * self.weight_T + loss_R * self.weight_R + loss_FL * self.weight_fl

        if self.enable_rel_pose and S >= 2:
            pred_c2w, valid_quat = vec9_to_c2w_4x4(
                pred_camera_params, (H, W), convention=self.convention
            )

        # ---- Relative pose loss ----
        if self.enable_rel_pose:
            zero = pred_camera_params.sum() * 0.0
            if S < 2:
                # Not enough valid frame pairs: skip without NaN.
                loss_dict["loss_rel_trans"] = zero.detach()
                loss_dict["loss_rel_rot"]   = zero.detach()
            else:
                quat_pair_ok = (
                    valid_quat.index_select(1, pair_source)
                    & valid_quat.index_select(1, pair_target)
                )
                rel_pair_weight = pair_weight * quat_pair_ok.to(pair_weight.dtype)
                gt_finite = torch.isfinite(gt_extrinsics_c2w).all(
                    dim=(-1, -2)
                )
                safe_gt_rel_c2w = torch.where(
                    gt_finite[..., None, None],
                    gt_extrinsics_c2w,
                    torch.eye(
                        4,
                        device=gt_extrinsics_c2w.device,
                        dtype=gt_extrinsics_c2w.dtype,
                    ),
                )
                gt_relative_poses = pairwise_relative_poses(
                    safe_gt_rel_c2w, pair_indices=pair_indices
                )
                trans_loss, rot_loss = self._compute_rel_pose_loss(
                    pred_c2w,
                    gt_extrinsics_c2w,
                    rel_pair_weight,
                    rot_pair_weight
                    * quat_pair_ok.to(rot_pair_weight.dtype),
                    pair_indices=pair_indices,
                    gt_relative_poses=gt_relative_poses,
                )
                loss = loss + self.weight_rel_trans * trans_loss + self.weight_rel_rot * rot_loss
                loss_dict["loss_rel_trans"] = trans_loss.detach()
                loss_dict["loss_rel_rot"]   = rot_loss.detach()
        # ---- Extra camera params loss (absolute + optional relative pose) ----
        if 'extra_camera_params' in preds and preds['extra_camera_params'] is not None:
            # Extra predictions are emitted by the same native output layer and
            # therefore use the same convention as the primary prediction.
            extra_params = preds['extra_camera_params']  # (N_extra, B, S, 9)
            n_extra = extra_params.shape[0]
            extra_loss_total = torch.zeros([], device=extra_params.device, dtype=extra_params.dtype)
            for ei in range(n_extra):
                extra_pred = extra_params[ei]  # (B, S, 9)
                e_T, e_R, e_FL = self._compute_abs_pose_loss(
                    extra_pred,
                    gt_camera_params,
                    pose_weight,
                    fov_weight,
                    pose_valid_cnt,
                    fov_valid_cnt,
                )
                e_loss = e_T * self.weight_T + e_R * self.weight_R + e_FL * self.weight_fl
                # Relative pose loss for this extra layer.
                if self.enable_rel_pose and S >= 2:
                    extra_pred_c2w, extra_valid_quat = vec9_to_c2w_4x4(
                        extra_params[ei], (H, W), convention=self.convention
                    )
                    extra_quat_pair_ok = (
                        extra_valid_quat.index_select(1, pair_source)
                        & extra_valid_quat.index_select(1, pair_target)
                    )
                    extra_rel_weight = pair_weight * extra_quat_pair_ok.to(pair_weight.dtype)
                    if gt_relative_poses is None:
                        gt_finite = torch.isfinite(gt_extrinsics_c2w).all(
                            dim=(-1, -2)
                        )
                        safe_gt_rel_c2w = torch.where(
                            gt_finite[..., None, None],
                            gt_extrinsics_c2w,
                            torch.eye(
                                4,
                                device=gt_extrinsics_c2w.device,
                                dtype=gt_extrinsics_c2w.dtype,
                            ),
                        )
                        gt_relative_poses = pairwise_relative_poses(
                            safe_gt_rel_c2w, pair_indices=pair_indices
                        )
                    e_trans, e_rot = self._compute_rel_pose_loss(
                        extra_pred_c2w,
                        gt_extrinsics_c2w,
                        extra_rel_weight,
                        rot_pair_weight
                        * extra_quat_pair_ok.to(rot_pair_weight.dtype),
                        pair_indices=pair_indices,
                        gt_relative_poses=gt_relative_poses,
                    )
                    e_loss = e_loss + self.weight_rel_trans * e_trans + self.weight_rel_rot * e_rot
                extra_loss_total = extra_loss_total + e_loss
            extra_loss_avg = extra_loss_total / max(n_extra, 1)
            loss = loss + self.extra_cam_weight * extra_loss_avg
            loss_dict["loss_extra_cam"] = extra_loss_avg.detach()

        return loss, loss_dict

    @property
    def name(self):
        return "CameraLoss"

    def __repr__(self):
        return (
            f"CameraLoss(convention={self.convention}, extra_cam_weight={self.extra_cam_weight}, "
            f"enable_rel_pose={self.enable_rel_pose}, "
            f"rel_pose_window_size={self.rel_pose_window_size}, "
            f"rel_pose_pair_direction={self.rel_pose_pair_direction}, "
            f"rel_pose_gap_gamma={self.rel_pose_gap_gamma}, "
            f"rel_pose_adjacent_weight="
            f"{self.rel_pose_adjacent_weight_mode if self.rel_pose_adjacent_weight is None else self.rel_pose_adjacent_weight})"
        )
