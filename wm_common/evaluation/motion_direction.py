"""Scale-invariant local motion direction diagnostics (never a loss).

Each endpoint pose is C2W. Directions are expressed in the source camera,
matching CameraLoss.pairwise_relative_poses. Reversed motion stays directed:
opposite translations count as 180 degrees, never zero.
"""

import torch


@torch.no_grad()
def local_motion_direction_metrics(
    pred_c2w,
    gt_c2w,
    frame_valid=None,
    *,
    min_gt_baseline=1e-3,
    relative_baseline=0.01,
    gap=1,
    prefix="adj",
):
    pred = pred_c2w.detach().float()
    gt = gt_c2w.detach().float()
    if pred.ndim == 3:
        pred = pred[None]
    if gt.ndim == 3:
        gt = gt[None]
    if pred.shape[:2] != gt.shape[:2] or gap < 1:
        raise ValueError("Pred/GT frame counts must match and gap must be positive")
    pred_finite = torch.isfinite(pred).all(dim=(-1, -2))
    gt_finite = torch.isfinite(gt).all(dim=(-1, -2))
    if frame_valid is not None:
        gt_finite = gt_finite & frame_valid.bool()
    p = torch.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
    g = torch.nan_to_num(gt, nan=0.0, posinf=0.0, neginf=0.0)
    pd = torch.einsum(
        "bsji,bsj->bsi", p[:, :-gap, :3, :3], p[:, gap:, :3, 3] - p[:, :-gap, :3, 3]
    )
    gd = torch.einsum(
        "bsji,bsj->bsi", g[:, :-gap, :3, :3], g[:, gap:, :3, 3] - g[:, :-gap, :3, 3]
    )
    pn = torch.linalg.vector_norm(pd, dim=-1)
    gn = torch.linalg.vector_norm(gd, dim=-1)
    pair = gt_finite[:, :-gap] & gt_finite[:, gap:]
    pred_pair = pred_finite[:, :-gap] & pred_finite[:, gap:]
    reference = (gn * pair).sum(-1, keepdim=True) / pair.sum(
        -1, keepdim=True
    ).clamp_min(1)
    threshold = torch.maximum(
        reference * relative_baseline, gn.new_tensor(min_gt_baseline)
    )
    moving = pair & (gn > threshold)
    defined = moving & pred_pair & (pn > 1e-8)
    pu = pd / pn.clamp_min(1e-8)[..., None]
    gu = gd / gn.clamp_min(1e-8)[..., None]
    angle = torch.rad2deg(
        torch.atan2(
            torch.linalg.vector_norm(torch.linalg.cross(pu, gu), dim=-1),
            (pu * gu).sum(-1),
        )
    )
    pp = torch.rad2deg(
        torch.atan2(pu[..., 1], torch.linalg.vector_norm(pu[..., [0, 2]], dim=-1))
    )
    gp = torch.rad2deg(
        torch.atan2(gu[..., 1], torch.linalg.vector_norm(gu[..., [0, 2]], dim=-1))
    )
    py = torch.rad2deg(torch.atan2(pu[..., 0], pu[..., 2]))
    gy = torch.rad2deg(torch.atan2(gu[..., 0], gu[..., 2]))
    yaw = (py - gy + 180).remainder(360) - 180
    count = defined.sum().float()
    den = count.clamp_min(1)

    def mean(x):
        return torch.where(defined, x, 0.0).sum() / den

    # A zero valid count is logged explicitly; zero means no observation here.
    return {
        f"{prefix}_{key}": value
        for key, value in {
            "direction_deg": mean(angle),
            "pitch_error_deg": mean(pp - gp),
            "pitch_abs_error_deg": mean((pp - gp).abs()),
            "yaw_abs_error_deg": mean(yaw.abs()),
            "pred_pitch_deg": mean(pp),
            "gt_pitch_deg": mean(gp),
            "direction_valid_pairs": count,
            "moving_gt_pairs": moving.sum().float(),
            "undefined_pred_fraction": (moving & ~defined).sum().float()
            / moving.sum().clamp_min(1),
        }.items()
    }


def direction_metrics_numpy(pred, gt):
    """Per-scene metrics in degrees, with GT distances measured in metres."""
    import numpy as np

    result = local_motion_direction_metrics(
        torch.as_tensor(np.asarray(pred)),
        torch.as_tensor(np.asarray(gt)),
        min_gt_baseline=0.05,
    )
    result = {k: float(v) for k, v in result.items()}
    if result["adj_direction_valid_pairs"] == 0:
        for k in result:
            if k.endswith("deg"):
                result[k] = float("nan")
    return result
