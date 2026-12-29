"""Combined supervised training objective for WorldMirror 3."""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import torch
import torch.nn as nn

from .camera import CameraLoss
from .depth import DepthLoss


class SupervisedLoss(nn.Module):
    """Supervise the final camera and depth outputs and each configured auxiliary layer.

    ``L_sup = w_cam * L_cam + w_depth * L_depth + w_aux * sum_{l in aux_layers} L_depth^l``
    """

    def __init__(
        self,
        cam_weight: float = 5.0,
        depth_weight: float = 1.0,
        aux_depth_weight: float = 0.5,
        aux_depth_layers: Sequence[int] = (16, 20),
        extra_cam_weight: float = 1.0,
        enable_rel_pose: bool = False,
        weight_rel_trans: float = 10.0,
        weight_rel_rot: float = 0.1,
        depth2normal_loss: bool = True,
        depth2pcd_enabled: bool = True,
        depth_ignore_datasets: Sequence[str] = (),
        depth2normal_ignore_datasets: Sequence[str] = (),
    ) -> None:
        super().__init__()
        self.cam_weight = float(cam_weight)
        self.depth_weight = float(depth_weight)
        self.aux_depth_weight = float(aux_depth_weight)

        self.cam_loss = CameraLoss(
            extra_cam_weight=extra_cam_weight,
            enable_rel_pose=enable_rel_pose,
            weight_rel_trans=weight_rel_trans,
            weight_rel_rot=weight_rel_rot,
        )
        self.depth_loss = DepthLoss(
            pred_depth_key="depth",
            pred_conf_key="depth_conf",
            pred_camera_params_key="camera_params",
            loss_suffix="",
            depth2normal_loss=depth2normal_loss,
            depth2pcd_enabled=depth2pcd_enabled,
            gt_downsample_to_pred=False,
            ignore_datasets=depth_ignore_datasets,
            depth2normal_ignore_datasets=depth2normal_ignore_datasets,
        )
        self.aux_depth_losses = nn.ModuleList([
            DepthLoss(
                pred_depth_key=f"depth_aux_l{int(layer_idx)}",
                pred_conf_key=f"depth_aux_l{int(layer_idx)}_conf",
                pred_camera_params_key="extra_camera_params",
                pred_camera_params_index=pos,
                loss_suffix=f"_aux_l{int(layer_idx)}",
                depth2normal_loss=False,
                depth2pcd_enabled=depth2pcd_enabled,
                gt_downsample_to_pred=True,
                ignore_datasets=depth_ignore_datasets,
            )
            for pos, layer_idx in enumerate(aux_depth_layers)
        ])

    def forward(
        self,
        preds: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if self.aux_depth_losses and (self.cam_loss.extra_cam_weight or self.depth_loss.depth2pcd_enabled):
            extra = preds.get("extra_camera_params")
            if extra is None:
                raise KeyError("Missing prediction: extra_camera_params")
            if len(extra) < len(self.aux_depth_losses):
                raise ValueError("extra_camera_params needs one camera per configured auxiliary layer")

        # Keep geometry and reductions in fp32 even under mixed-precision training.
        with torch.autocast(device_type=preds["camera_params"].device.type, enabled=False):
            l_cam, logs = self.cam_loss(preds, batch)
            l_depth, depth_logs = self.depth_loss(preds, batch)
            logs.update(depth_logs)
            total = self.cam_weight * l_cam + self.depth_weight * l_depth
            for aux_loss in self.aux_depth_losses:
                l_aux, aux_logs = aux_loss(preds, batch)
                total = total + self.aux_depth_weight * l_aux
                logs.update(aux_logs)

        if "bad_case" in batch and batch["bad_case"].any():
            total = total * 0
            logs = {key: value * 0 for key, value in logs.items()}
        logs["loss_total"] = total.detach()
        return total, logs
