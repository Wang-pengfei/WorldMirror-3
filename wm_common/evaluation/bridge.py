from typing import Any, Dict
import numpy as np
import torch


def _inv_se3(mat):
    """Closed-form SE(3) inverse for (4,4) or (N,4,4)."""
    single = mat.ndim == 2
    if single:
        mat = mat[np.newaxis]
    R = mat[:, :3, :3]
    t = mat[:, :3, 3:]
    Rt = np.swapaxes(R, -1, -2)
    inv = np.zeros_like(mat)
    inv[:, :3, :3] = Rt
    inv[:, :3, 3:] = -np.matmul(Rt, t)
    inv[:, 3, 3] = 1.0
    return inv[0] if single else inv


def _scalar_from_batch(x):
    """Read a scene-wide field repeated across views."""
    if isinstance(x, (list, tuple)):
        return _scalar_from_batch(x[0])
    if isinstance(x, torch.Tensor):
        return x.reshape(-1)[0].item()
    if isinstance(x, np.ndarray):
        return x.reshape(-1)[0].item()
    return x


def _extract_sb_scene_from_batched_inputs(batched_inputs) -> Dict[str, Any]:
    """Read one scene from wm_common.evaluate.compose, preserving raw camera poses.

    Expected fields:
        img:               tensor (1, N, 3, H, W)  -- also returned as
                           images_raw (already in [0, 1]).
        depthmap:          tensor (1, N, H, W)     -- gt depth.
        camera_intrs:      tensor (1, N, 3, 3)     -- gt intrinsics.
        sb_gt_c2w:         tensor (1, N, 3, 4)     -- gt c2w (raw, unaligned).
        sb_valid_mask:     tensor (1, N, H, W) uint8.
        sb_sky_mask:       tensor (1, N, H, W) uint8.
        sb_scene_id:       list[str] length N   (all identical).
        sb_source_dataset: list[str] length N.
        sb_view_density:   list[str] length N.
        sb_frame_index:    list[int] length N.
        sb_eval_metrics_csv:      list[str] length N.
        sb_depth_alignment:       list[str] length N.
        sb_supports_metric_depth: list[bool] length N.
        sb_gt_mesh_path:   list[str] length N ("" -> None).
    """

    def _to_np(t):
        if isinstance(t, torch.Tensor):
            t = t.detach()
            if t.dtype == torch.bfloat16:
                t = t.float()
            return t.to("cpu", non_blocking=False).numpy().copy()
        return np.array(t, copy=True)

    images_raw = _to_np(batched_inputs["img"])[0]
    gt_depth = _to_np(batched_inputs["depthmap"])[0]
    gt_intr = _to_np(batched_inputs["camera_intrs"])[0]
    gt_c2w = _to_np(batched_inputs["sb_gt_c2w"])[0]
    valid = _to_np(batched_inputs["sb_valid_mask"])[0].astype(bool)
    sky_u8 = _to_np(batched_inputs["sb_sky_mask"])[0]
    has_sky = _scalar_from_batch(batched_inputs.get("sb_has_sky_mask", False))
    sky_mask = sky_u8.astype(bool) if has_sky else None
    scene_id = _scalar_from_batch(batched_inputs["sb_scene_id"])
    source_dataset = _scalar_from_batch(batched_inputs["sb_source_dataset"])
    view_density = _scalar_from_batch(batched_inputs["sb_view_density"])
    native_tags = {
        "view_density": view_density,
        "data_type": _scalar_from_batch(
            batched_inputs.get("sb_tag_data_type", "unknown")
        ),
        "environment": _scalar_from_batch(
            batched_inputs.get("sb_tag_environment", "unknown")
        ),
        "dynamics": _scalar_from_batch(
            batched_inputs.get("sb_tag_dynamics", "unknown")
        ),
        "view_type": _scalar_from_batch(
            batched_inputs.get("sb_tag_view_type", "unknown")
        ),
    }
    eval_metrics_csv = _scalar_from_batch(batched_inputs["sb_eval_metrics_csv"])
    depth_alignment = _scalar_from_batch(batched_inputs["sb_depth_alignment"])
    supports_metric_depth = bool(
        _scalar_from_batch(batched_inputs["sb_supports_metric_depth"])
    )
    gt_mesh_path_str = _scalar_from_batch(batched_inputs["sb_gt_mesh_path"])
    gt_mesh_path = gt_mesh_path_str if gt_mesh_path_str else None
    trajectory_protocol = _scalar_from_batch(
        batched_inputs.get("sb_trajectory_protocol", "spatialbench")
    )
    frame_indices_raw = batched_inputs["sb_frame_index"]
    if isinstance(frame_indices_raw, (list, tuple)):
        frame_indices = [int(x) for x in frame_indices_raw]
    else:
        frame_indices = _to_np(frame_indices_raw).reshape(-1).astype(int).tolist()
    scene = {
        "scene_id": scene_id,
        "source_dataset": source_dataset,
        "tags": native_tags,
        "frame_indices": frame_indices,
        "images_raw": torch.as_tensor(images_raw),
        "depth": gt_depth.astype(np.float32),
        "extrinsic": gt_c2w.astype(np.float32),
        "intrinsic": gt_intr.astype(np.float32),
        "valid_mask": valid,
        "sky_mask": sky_mask,
    }
    eval_cfg = {
        "eval_metrics": tuple((m for m in eval_metrics_csv.split(",") if m)),
        "depth_alignment": depth_alignment,
        "supports_metric_depth": supports_metric_depth,
        "gt_mesh_path": gt_mesh_path,
        "trajectory_protocol": str(trajectory_protocol),
    }
    return (scene, eval_cfg)


def extract_predictions(
    preds: Dict[str, torch.Tensor],
) -> Dict[str, np.ndarray]:
    """Convert the pipeline's single-scene predictions to first-frame coordinates."""
    depth = preds["depth"][0].detach().float().cpu().numpy()
    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    c2w = preds["camera_poses"][0].detach().float().cpu().numpy()
    aligned = np.matmul(_inv_se3(c2w[0]), c2w)
    return {
        "pred_depth": depth,
        "pred_pose": aligned[:, :3, :4],
        "w2c_extrinsics": _inv_se3(aligned)[:, :3, :4],
        "pred_intrinsic": preds["camera_intrs"][0].detach().float().cpu().numpy(),
    }
