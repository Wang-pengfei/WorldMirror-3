from collections import OrderedDict

from .container import BaseLoss
from .utils import (
    check_and_fix_inf_nan, regression_loss, Depth2Normal,
    batched_masked_per_frame_quantile_mean,
    batched_masked_per_frame_quantile_stats,
    distributed_mean_from_local_sum,
    distributed_regression_loss,
)
import torch

class DepthLoss(BaseLoss):
    """Depth loss"""

    def __init__(
        self,
        gamma=1.0,
        alpha=0.2,
        gradient_loss_fn=None,
        valid_range=0.98,
        loss_type='L2',
        ignore_datasets=[],
        depth2normal_loss=False,
        depth2normal_weight=1.0,
        ignore_real_data_d2n=False,
        realdata_depth2normal_weight=None,
        # ---- depth-to-pointcloud loss options ----
        # Unproject a depth map to a point cloud using a camera pose +
        # GT intrinsics and supervise against ``gts['pts3d']`` (world-space).
        # Three supervision variants can be enabled independently, each with
        # its own weight (all default disabled for backward compatibility):
        #   * ``predpose_gtdepth``  : pred pose + GT depth   -> supervises pose
        #   * ``gtpose_preddepth``  : GT pose   + pred depth -> supervises depth
        #   * ``predpose_preddepth``: pred pose + pred depth -> joint consistency
        # Shared options (loss type, conf weighting, etc.) are listed below.
        #
        # Legacy options (kept for backward compatibility with existing
        # configs). ``depth2pcd_loss=True`` + ``depth2pcd_pose_source`` will be
        # mapped onto the new variants:
        #   - pose_source='gt'  -> gtpose_preddepth
        #   - pose_source='pred'-> predpose_preddepth
        depth2pcd_loss=False,
        depth2pcd_weight=1.0,
        depth2pcd_pose_source='gt',  # 'gt' or 'pred' (legacy only)
        # New independent variant switches + weights
        depth2pcd_predpose_gtdepth_enabled=False,
        depth2pcd_predpose_gtdepth_weight=1.0,
        depth2pcd_gtpose_preddepth_enabled=False,
        depth2pcd_gtpose_preddepth_weight=1.0,
        depth2pcd_predpose_preddepth_enabled=False,
        depth2pcd_predpose_preddepth_weight=1.0,
        # Shared options across all variants
        depth2pcd_loss_type='L2',    # 'L1' or 'L2'
        depth2pcd_use_conf=True,     # weight by pred_depth_conf (only when depth_source='pred')
        # ---- Point Gradient Matching (PGM) loss options ----
        # When enabled, an additional gradient-matching loss is computed on
        # the unprojected world-space point cloud produced by depth2pcd
        # variants. This supervises the local 3D structure (gradients along
        # x/y image axes) rather than absolute positions only. PGM is added
        # to whichever depth2pcd variants are enabled (predpose+gtdepth /
        # gtpose+preddepth / predpose+preddepth). Each variant's PGM term
        # is multiplied by ``pgm_loss_weight`` (a *scalar*; the variant
        # weight itself is not applied again).
        enable_pgm_loss=False,
        pgm_loss_weight=1.0,
        # Process PGM in temporal chunks and activation-checkpoint each chunk.
        # PGM creates several dense ``[..., 3]`` FP32 tensors; evaluating all
        # 320 frames at once can add multiple GiB at the end of the forward.
        # Chunking is mathematically equivalent because quantile filtering is
        # independent for every temporal frame.
        pgm_chunk_frames=64,
        # Recompute each PGM chunk during backward to reduce peak memory.
        pgm_gradient_checkpoint=True,
        # Minimum (camera-frame) depth in meters. Pixels whose camera-space
        # depth is below this threshold (or non-positive) are excluded from
        # the PGM pair-mask before normalisation, to avoid the divide-by-
        # near-zero blow-ups that occur when surfaces are very close to the
        # camera or when predicted depth becomes (slightly) negative.
        pgm_depth_min=0.05,
        camera_param_convention="w2c",
        use_dpt_frame_sharded_loss=False,
    ):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.gradient_loss_fn = gradient_loss_fn
        self.valid_range = valid_range
        self.loss_type = loss_type
        self.ignore_datasets = ignore_datasets
        self.depth2normal_loss_enabled = depth2normal_loss
        if self.depth2normal_loss_enabled:
            self.depth2normal = Depth2Normal()
            self.depth2normal_weight = depth2normal_weight
            self.ignore_real_data_d2n = ignore_real_data_d2n
            self.realdata_depth2normal_weight = realdata_depth2normal_weight

        # depth-to-pointcloud loss
        assert depth2pcd_pose_source in ('gt', 'pred'), (
            f"depth2pcd_pose_source must be 'gt' or 'pred', got '{depth2pcd_pose_source}'"
        )
        assert depth2pcd_loss_type in ('L1', 'L2'), (
            f"depth2pcd_loss_type must be 'L1' or 'L2', got '{depth2pcd_loss_type}'"
        )

        # Shared options
        self.depth2pcd_loss_type = depth2pcd_loss_type
        self.depth2pcd_use_conf = depth2pcd_use_conf

        # Back-compat: map legacy ``depth2pcd_loss`` onto the new variants.
        # Legacy always used pred depth, with pose controlled by pose_source.
        legacy_gtpose_preddepth_w = 0.0
        legacy_predpose_preddepth_w = 0.0
        if depth2pcd_loss:
            if depth2pcd_pose_source == 'gt':
                legacy_gtpose_preddepth_w = depth2pcd_weight
            else:
                legacy_predpose_preddepth_w = depth2pcd_weight

        # Resolve final enabled flags and weights by merging legacy + new.
        self.depth2pcd_predpose_gtdepth_enabled = bool(depth2pcd_predpose_gtdepth_enabled)
        self.depth2pcd_predpose_gtdepth_weight = float(depth2pcd_predpose_gtdepth_weight)

        self.depth2pcd_gtpose_preddepth_enabled = bool(
            depth2pcd_gtpose_preddepth_enabled or legacy_gtpose_preddepth_w > 0
        )
        # If legacy enabled and new flag not, use legacy weight; else use new weight.
        self.depth2pcd_gtpose_preddepth_weight = float(
            depth2pcd_gtpose_preddepth_weight
            if depth2pcd_gtpose_preddepth_enabled
            else (legacy_gtpose_preddepth_w or depth2pcd_gtpose_preddepth_weight)
        )

        self.depth2pcd_predpose_preddepth_enabled = bool(
            depth2pcd_predpose_preddepth_enabled or legacy_predpose_preddepth_w > 0
        )
        self.depth2pcd_predpose_preddepth_weight = float(
            depth2pcd_predpose_preddepth_weight
            if depth2pcd_predpose_preddepth_enabled
            else (legacy_predpose_preddepth_w or depth2pcd_predpose_preddepth_weight)
        )

        # Any variant active?
        self.depth2pcd_loss_enabled = (
            self.depth2pcd_predpose_gtdepth_enabled
            or self.depth2pcd_gtpose_preddepth_enabled
            or self.depth2pcd_predpose_preddepth_enabled
        )

        # PGM (point gradient matching) on unprojected point cloud
        self.enable_pgm_loss = bool(enable_pgm_loss)
        self.pgm_loss_weight = float(pgm_loss_weight)
        self.pgm_chunk_frames = int(pgm_chunk_frames)
        if self.pgm_chunk_frames <= 0:
            raise ValueError("pgm_chunk_frames must be positive")
        self.pgm_gradient_checkpoint = bool(pgm_gradient_checkpoint)
        self.pgm_depth_min = float(pgm_depth_min)
        from wm_common.utils.camera import validate_camera_pose_convention
        self.camera_param_convention = validate_camera_pose_convention(
            camera_param_convention
        )
        self.use_dpt_frame_sharded_loss = bool(use_dpt_frame_sharded_loss)
        self._pixel_grid_cache = OrderedDict()
        self._pixel_grid_cache_max = 16

    def _pixel_grid(self, height, width, device, dtype=torch.float32):
        """Return a cached homogeneous ``[u, v, 1]`` image grid."""
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        key = (int(height), int(width), device.type, device.index, dtype)
        grid = self._pixel_grid_cache.get(key)
        if grid is None:
            y, x = torch.meshgrid(
                torch.arange(height, device=device, dtype=dtype),
                torch.arange(width, device=device, dtype=dtype),
                indexing='ij',
            )
            grid = torch.stack([x, y, torch.ones_like(x)], dim=-1).view(
                1, 1, height, width, 3
            )
            self._pixel_grid_cache[key] = grid
            self._pixel_grid_cache.move_to_end(key)
            while len(self._pixel_grid_cache) > self._pixel_grid_cache_max:
                self._pixel_grid_cache.popitem(last=False)
        else:
            self._pixel_grid_cache.move_to_end(key)
        return grid

    @staticmethod
    def _slice_frame_shard(preds, gts):
        """Return local DPT predictions and matching GT/camera frame slices."""
        shard = preds.get("_dpt_frame_shard")
        if shard is None or int(shard.get("batch_size", 0)) < 1:
            return None
        start = int(shard["start"])
        end = int(shard["end"])
        total = int(shard["total"])
        if (
            int(shard["count"]) <= 0
            or total != int(shard["sequence_length"])
            or total < int(shard.get("group_size", 1))
            or preds.get("_local_depth") is None
            or preds.get("_local_depth_conf") is None
            or preds["_local_depth"].shape[:2] != (int(shard["batch_size"]), end - start)
            or not (0 <= start < end <= total)
        ):
            return None

        local_preds = dict(preds)
        local_preds["depth"] = preds["_local_depth"]
        local_preds["depth_conf"] = preds["_local_depth_conf"]
        sharded_camera = preds.get("_dpt_sharded_camera_params")
        if sharded_camera is not None:
            local_preds["camera_params"] = sharded_camera[:, start:end]
        for key in ("camera_params_d2pcd", "camera_poses", "camera_intrs"):
            value = preds.get(key)
            if torch.is_tensor(value) and value.ndim >= 2 and value.shape[1] == total:
                local_preds[key] = value[:, start:end]

        local_gts = {}
        for key, value in gts.items():
            if torch.is_tensor(value) and value.ndim >= 2 and value.shape[1] == total:
                local_gts[key] = value[:, start:end]
            else:
                local_gts[key] = value
        enhanced_mask = gts.get("valid_mask_from_enhanced_normal")
        if torch.is_tensor(enhanced_mask):
            local_gts["_dpt_use_enhanced_normal"] = enhanced_mask.flatten(1).any(dim=1)
        return local_preds, local_gts

    def compute_loss(self, preds, gts, dpt_sp_group=None):
        if 'depth' not in preds or 'depth_conf' not in preds:
            return 0, {}

        has_local_only_outputs = preds.get("_dpt_frame_shard") is not None
        if has_local_only_outputs and not self.use_dpt_frame_sharded_loss:
            raise RuntimeError(
                "model returned frame-local DPT outputs but DepthLoss "
                "use_dpt_frame_sharded_loss is disabled"
            )
        if has_local_only_outputs and dpt_sp_group is None:
            raise RuntimeError(
                "frame-local DPT outputs require dpt_sp_group for global loss reduction"
            )
        sharded = None
        if self.use_dpt_frame_sharded_loss and dpt_sp_group is not None:
            sharded = self._slice_frame_shard(preds, gts)
        if has_local_only_outputs and sharded is None:
            raise RuntimeError("invalid DPT frame-shard metadata")
        base_preds, base_gts = sharded if sharded is not None else (preds, gts)
        reduction_group = dpt_sp_group if sharded is not None else None

        # Extract predictions and ground truth
        pred_depth = base_preds['depth']
        pred_depth_conf = base_preds['depth_conf']
        gt_depth = base_gts['depthmap']
        gt_depth_mask = base_gts['valid_mask']

        # Check and fix numerical issues in ground truth
        gt_depth = check_and_fix_inf_nan(gt_depth, "gt_depth")
        gt_depth = gt_depth[..., None]              # (B, H, W, 1)

        original_valid_count = gt_depth_mask.sum()
        enough_valid_depth = original_valid_count >= 100
        # For each batch, set weight to 0 if the dataset is in ignore_datasets.
        B, S, _, H, W = base_gts['img'].shape
        dataset_name = base_gts['dataset']
        ignored_batch_indices = [
            bi
            for bi in range(B)
            if dataset_name[0][bi] in self.ignore_datasets
        ]
        if ignored_batch_indices:
            # Avoid copying four full-resolution, full-sequence tensors on the
            # overwhelmingly common path where no sample is ignored.
            pred_depth = pred_depth.clone()
            pred_depth_conf = pred_depth_conf.clone()
            gt_depth = gt_depth.clone()
            gt_depth_mask = gt_depth_mask.clone()
            for bi in ignored_batch_indices:
                pred_depth[bi] *= 0.0
                pred_depth_conf[bi] *= 0.0
                gt_depth[bi] *= 0.0
                gt_depth_mask[bi] = (gt_depth_mask[bi] * 0).bool()

        # Compute confidence-weighted regression loss with optional gradient
        # loss. Select the legacy insufficient-data zero on-device to avoid a
        # per-step GPU-to-CPU synchronization.
        if reduction_group is None:
            loss_conf, loss_grad, loss_reg = regression_loss(
                pred_depth, gt_depth, gt_depth_mask,
                conf=pred_depth_conf,
                gradient_loss_fn=self.gradient_loss_fn,
                gamma=self.gamma,
                alpha=self.alpha,
                valid_range=self.valid_range,
                loss_name='depth',
                loss_type=self.loss_type
            )
            enough_valid_depth = enough_valid_depth.to(loss_reg.dtype)
            loss_conf = loss_conf * enough_valid_depth
            loss_reg = loss_reg * enough_valid_depth
            loss_grad = loss_grad * enough_valid_depth
        else:
            loss_conf, loss_grad, loss_reg = distributed_regression_loss(
                pred_depth,
                gt_depth,
                gt_depth_mask,
                reduction_group,
                conf=pred_depth_conf,
                gradient_loss_fn=self.gradient_loss_fn,
                gamma=self.gamma,
                alpha=self.alpha,
                valid_range=self.valid_range,
                loss_name='depth',
                loss_type=self.loss_type,
                local_gate_count=original_valid_count,
            )
        loss_dict = {
            "loss_conf_depth": loss_conf,
            "loss_reg_depth": loss_reg,
            "loss_grad_depth": loss_grad,
        }

        geometry_preds, geometry_gts = (
            sharded if sharded is not None else (preds, gts)
        )
        geometry_group = reduction_group

        # Depth-to-normal consistency loss
        if self.depth2normal_loss_enabled:
            loss_d2n = self._compute_depth2normal_loss(
                geometry_preds, geometry_gts, self.ignore_real_data_d2n,
                weight=self.depth2normal_weight,
                realdata_weight=self.realdata_depth2normal_weight,
                reduction_group=geometry_group,
            )
        else:
            loss_d2n = torch.tensor(0.0, device=pred_depth.device, requires_grad=True)
        loss_dict["loss_depth2normal"] = loss_d2n

        # Depth-to-pointcloud consistency losses (3 independent variants)
        zero = torch.tensor(0.0, device=pred_depth.device, requires_grad=True)
        loss_pgm_pg = zero
        loss_pgm_gp = zero
        loss_pgm_pp = zero
        if self.depth2pcd_loss_enabled:
            if self.depth2pcd_predpose_gtdepth_enabled:
                loss_d2pcd_pg, loss_pgm_pg = self._compute_depth2pcd_variant(
                    geometry_preds, geometry_gts,
                    pose_source='pred', depth_source='gt',
                    weight=self.depth2pcd_predpose_gtdepth_weight,
                    reduction_group=geometry_group,
                )
            else:
                loss_d2pcd_pg = zero
            if self.depth2pcd_gtpose_preddepth_enabled:
                loss_d2pcd_gp, loss_pgm_gp = self._compute_depth2pcd_variant(
                    geometry_preds, geometry_gts,
                    pose_source='gt', depth_source='pred',
                    weight=self.depth2pcd_gtpose_preddepth_weight,
                    reduction_group=geometry_group,
                )
            else:
                loss_d2pcd_gp = zero
            if self.depth2pcd_predpose_preddepth_enabled:
                loss_d2pcd_pp, loss_pgm_pp = self._compute_depth2pcd_variant(
                    geometry_preds, geometry_gts,
                    pose_source='pred', depth_source='pred',
                    weight=self.depth2pcd_predpose_preddepth_weight,
                    reduction_group=geometry_group,
                )
            else:
                loss_d2pcd_pp = zero
        else:
            loss_d2pcd_pg = zero
            loss_d2pcd_gp = zero
            loss_d2pcd_pp = zero
        loss_dict["loss_depth2pcd_predpose_gtdepth"] = loss_d2pcd_pg
        loss_dict["loss_depth2pcd_gtpose_preddepth"] = loss_d2pcd_gp
        loss_dict["loss_depth2pcd_predpose_preddepth"] = loss_d2pcd_pp
        loss_d2pcd = loss_d2pcd_pg + loss_d2pcd_gp + loss_d2pcd_pp
        loss_dict["loss_depth2pcd"] = loss_d2pcd

        # PGM (point gradient matching) on unprojected point clouds.
        loss_pgm = loss_pgm_pg + loss_pgm_gp + loss_pgm_pp
        loss_dict["loss_depth2pcd_pgm_predpose_gtdepth"] = loss_pgm_pg
        loss_dict["loss_depth2pcd_pgm_gtpose_preddepth"] = loss_pgm_gp
        loss_dict["loss_depth2pcd_pgm_predpose_preddepth"] = loss_pgm_pp
        loss_dict["loss_depth2pcd_pgm"] = loss_pgm

        # Compute total depth loss
        loss = (
            loss_dict["loss_conf_depth"]
            + loss_dict["loss_reg_depth"]
            + loss_dict["loss_grad_depth"]
            + loss_d2n
            + loss_d2pcd
            + loss_pgm
        )
        return loss, loss_dict

    def _compute_depth2normal_loss(self, preds, gts, ignore_real_data_d2n=False, weight=1.0, realdata_weight=None, reduction_group=None):
        """Compute angular loss between pred-depth-derived normal and GT enhanced normal.
        Also stores the pred-depth-derived normals into preds['pred_depth2normal'] for visualization."""
        gt_normals = gts.get("normals", None)
        intrinsics = gts.get("camera_intrs", None)
        pred_depth = preds.get("depth", None)

        # Need all inputs
        if gt_normals is None or intrinsics is None or pred_depth is None:
            return torch.tensor(0.0, device=preds['depth'].device, requires_grad=True)

        device = pred_depth.device
        # pred_depth: (B, S, H, W, 1), gt_normals: (B, S, H, W, 3)
        # intrinsics: (B, S, 3, 3)
        B, S, H, W, _ = pred_depth.shape

        # Determine mask: prefer valid_mask_from_enhanced_normal, fallback to valid_mask per-batch
        enh_mask = gts.get("valid_mask_from_enhanced_normal", None)
        base_mask = gts.get("valid_mask", None)
        if base_mask is None:
            return torch.tensor(0.0, device=device, requires_grad=True)

        if enh_mask is not None:
            # Per-batch: use enh_mask if it has any True, else fallback to valid_mask
            use_enh = gts.get("_dpt_use_enhanced_normal")
            if use_enh is None:
                use_enh = enh_mask.flatten(1).any(dim=1)  # (B,)
            mask = torch.where(use_enh[:, None, None, None], enh_mask, base_mask)
        else:
            mask = base_mask

        # Determine which batches are real data (real datasets have non-trivial enh_mask)
        is_real = None
        if enh_mask is not None:
            is_real = gts.get("_dpt_use_enhanced_normal")
            if is_real is None:
                is_real = enh_mask.flatten(1).any(dim=1)  # (B,) True for real data

        # When ignore_real_data_d2n is enabled, zero out mask for real data batches
        if ignore_real_data_d2n and is_real is not None:
            mask = mask & ~is_real[:, None, None, None]

        # Apply ignore_datasets mask (per-batch): datasets listed in
        # ignore_datasets (e.g. sparse-pointcloud sets that only supply usable
        # pose) must NOT contribute a depth2normal term. Mirrors the same
        # per-batch filtering already done for the base depth regression and
        # depth2pcd variants. Without this, an ignored dataset's depth2normal
        # loss would still be computed from its (garbage/sparse) depth.
        if self.ignore_datasets:
            dataset_name = gts.get('dataset', None)
            if dataset_name is not None:
                ig_bi = [dataset_name[0][bi] in self.ignore_datasets
                         for bi in range(mask.shape[0])]
                if any(ig_bi):
                    mask = mask.clone()
                    for bi, ig in enumerate(ig_bi):
                        if ig:
                            mask[bi] = False

        with torch.amp.autocast("cuda", enabled=False):
            # Reshape for Depth2Normal: (B*S, 1, H, W)
            depth_flat = pred_depth.reshape(B * S, H, W, 1).permute(0, 3, 1, 2).float()  # (B*S, 1, H, W)
            intr_flat = intrinsics.reshape(B * S, 3, 3).float()
            mask_flat = mask.reshape(B * S, 1, H, W).bool()

            # Depth2Normal: returns normals (B*S, 3, H, W), normal_masks (B*S, 1, H, W)
            pred_normals, pred_normal_masks = self.depth2normal(depth_flat, intr_flat, mask_flat, scale=1.0)

        # Save pred-depth-derived normals for visualization: (B, S, 3, H, W)
        preds['pred_depth2normal'] = pred_normals.reshape(B, S, 3, H, W).detach()

        # pred_normals: (B*S, 3, H, W) -> (B*S, H, W, 3)
        pred_normals = pred_normals.permute(0, 2, 3, 1)  # (B*S, H, W, 3)
        # GT normals: (B, S, H, W, 3) -> (B*S, H, W, 3)
        gt_norm_flat = gt_normals.reshape(B * S, H, W, 3).float()
        # Intersect mask with pred_normal_masks from Depth2Normal
        mask_flat_2d = mask.reshape(B * S, H, W)
        pred_normal_masks_flat = pred_normal_masks.squeeze(1).bool()  # (B*S, H, W)
        valid = mask_flat_2d & pred_normal_masks_flat

        # Angular Loss (AL): acos(cosine_similarity)
        dot = torch.cosine_similarity(pred_normals, gt_norm_flat, dim=-1)
        # Filter near-parallel cases for numerical stability
        stable = valid & (dot.detach() < 0.999) & (dot.detach() > -0.999)
        stable_f = stable.to(dot.dtype)
        stable_count = stable_f.sum()
        safe_dot = torch.where(stable, dot, torch.zeros_like(dot))
        al = torch.acos(safe_dot) * stable_f
        al = check_and_fix_inf_nan(al, "loss_depth2normal")

        # Build per-pixel weight: real data uses realdata_weight, others use weight
        if realdata_weight is not None and not ignore_real_data_d2n and is_real is not None:
            is_real_expanded = is_real.unsqueeze(1).expand(B, S).reshape(B * S)  # (B*S,)
            # Per-pixel weight map: (B*S, H, W)
            pw = torch.where(is_real_expanded[:, None, None].expand(-1, H, W), realdata_weight, weight)
            selected_weight = pw * stable_f
            return distributed_mean_from_local_sum(
                (al * pw).sum(),
                selected_weight.sum(),
                reduction_group,
                average_gradients_across_group=False,
                local_gate_count=stable_count,
                min_count=10,
            )
        else:
            return distributed_mean_from_local_sum(
                al.sum() * weight,
                stable_count,
                reduction_group,
                average_gradients_across_group=False,
                local_gate_count=stable_count,
                min_count=10,
            )

    def _compute_depth2pcd_variant(self, preds, gts, pose_source, depth_source, weight, reduction_group=None):
        """Generic depth-to-pointcloud loss with configurable pose/depth sources.

        Unprojects a depth map (GT or pred) to a point cloud using a camera
        pose (GT or pred) + GT intrinsics, then supervises it against the GT
        world-space ``gts['pts3d']`` point cloud. Three variants can be used:

            (pose_source, depth_source) =
                ('pred', 'gt')   -> pose receives 3D supervision
                ('gt',   'pred') -> depth receives 3D supervision
                ('pred', 'pred') -> joint pose/depth consistency

        Confidence weighting (``depth2pcd_use_conf``) is only applied when
        ``depth_source='pred'`` (the conf comes from the depth head).

        Args:
            preds: dict containing 'depth' (B, S, H, W, 1), optionally
                'depth_conf' (B, S, H, W) and 'camera_params' (B, S, 9).
            gts: dict containing 'pts3d' (B, S, H, W, 3), 'depthmap'
                (B, S, H, W), 'valid_mask' (B, S, H, W), 'camera_intrs'
                (B, S, 3, 3) and 'camera_poses' (B, S, 4, 4) c2w matrices.
            pose_source: 'gt' or 'pred'.
            depth_source: 'gt' or 'pred'.
            weight: scalar multiplier for the final loss.

        Returns:
            Tuple of (d2pcd_loss, pgm_loss). ``d2pcd_loss`` is already
            multiplied by ``weight``; ``pgm_loss`` is multiplied by
            ``self.pgm_loss_weight`` (and is zero when PGM is disabled).
        """
        assert pose_source in ('gt', 'pred')
        assert depth_source in ('gt', 'pred')

        pred_depth = preds.get('depth', None)
        gt_depth = gts.get('depthmap', None)
        gt_pts3d = gts.get('pts3d', None)
        intrinsics = gts.get('camera_intrs', None)
        gt_c2w = gts.get('camera_poses', None)
        valid_mask = gts.get('valid_mask', None)

        device = (
            pred_depth.device if pred_depth is not None
            else (gt_pts3d.device if gt_pts3d is not None else torch.device('cuda'))
        )

        zero_pair = (
            torch.tensor(0.0, device=device, requires_grad=True),
            torch.tensor(0.0, device=device, requires_grad=True),
        )

        # Validate availability of required inputs
        if (gt_pts3d is None or intrinsics is None or gt_c2w is None or valid_mask is None):
            return zero_pair
        if depth_source == 'pred' and pred_depth is None:
            return zero_pair
        if depth_source == 'gt' and gt_depth is None:
            return zero_pair

        # Select pose
        if pose_source == 'gt':
            c2w = gt_c2w  # (B, S, 4, 4)
        else:
            # In framewise (straight-head) TRAINING, the per-frame preds carry the
            # detached per-frame camera params under ``camera_params_d2pcd`` (the
            # plain ``camera_params`` key is intentionally left absent so the
            # per-frame CameraLoss stays a no-op). Fall back to ``camera_params``
            # for the full-sequence / default-head paths.
            pred_camera_params = preds.get(
                'camera_params_d2pcd', preds.get('camera_params', None)
            )
            if pred_camera_params is None:
                return zero_pair
            from .camera import vec9_to_c2w_4x4
            _, _, _, H_in, W_in = gts['img'].shape
            c2w, _valid_quat = vec9_to_c2w_4x4(
                pred_camera_params,
                (H_in, W_in),
                convention=self.camera_param_convention,
            )
            # Guard against NaN/Inf: fallback to GT for bad batches
            bad = (
                torch.isnan(c2w).any(dim=(-1, -2))
                | torch.isinf(c2w).any(dim=(-1, -2))
            )  # (B, S)
            c2w = torch.where(bad[..., None, None], gt_c2w, c2w)

        # Select depth
        if depth_source == 'pred':
            depth_src = pred_depth.squeeze(-1)  # (B, S, H, W)
        else:
            # GT depth: no gradient needed through it
            depth_src = gt_depth  # (B, S, H, W)

        # Apply ignore_datasets mask (per-batch)
        B, S, _, H, W = gts['img'].shape
        dataset_name = gts['dataset']
        ig_mask_b = torch.ones(B, dtype=torch.bool, device=device)
        has_unignored_batch = False
        for bi in range(B):
            if dataset_name[0][bi] in self.ignore_datasets:
                ig_mask_b[bi] = False
            else:
                has_unignored_batch = True

        # Compose final per-pixel mask: gt valid_mask AND not-ignored datasets
        valid = valid_mask & ig_mask_b[:, None, None, None]  # (B, S, H, W)
        if not has_unignored_batch:
            return zero_pair
        valid_pixel_count = valid.sum()

        with torch.amp.autocast('cuda', enabled=False):
            depth = depth_src.float()              # (B, S, H, W)
            intr = intrinsics.float()              # (B, S, 3, 3)
            c2w_f = c2w.float()                    # (B, S, 4, 4)

            # Pixel grid (H, W)
            pix = self._pixel_grid(
                H, W, device, dtype=torch.float32
            ).expand(B, S, H, W, 3)

            # Backproject to camera frame
            try:
                inv_K = torch.linalg.inv(intr)                      # (B, S, 3, 3)
            except Exception:
                inv_K = torch.linalg.inv(intr.cpu()).to(device)
            rays = torch.einsum('bsij,bshwj->bshwi', inv_K, pix)
            pts_cam = rays * depth.unsqueeze(-1)                    # (B, S, H, W, 3)

            # Transform to world frame
            R = c2w_f[..., :3, :3]                                  # (B, S, 3, 3)
            t = c2w_f[..., :3, 3]                                   # (B, S, 3)
            pts_world = torch.einsum('bsij,bshwj->bshwi', R, pts_cam) + t[:, :, None, None, :]

        # Confidence weighting only meaningful when depth_source='pred'
        conf = preds.get('depth_conf', None)
        use_conf = self.depth2pcd_use_conf and (depth_source == 'pred') and (conf is not None)

        gt_pts = gt_pts3d.float()
        gt_pts = check_and_fix_inf_nan(gt_pts, "gt_pts3d_for_d2pcd")

        diff = pts_world - gt_pts                                   # (B, S, H, W, 3)
        if self.depth2pcd_loss_type == 'L2':
            per_pixel = torch.norm(diff, dim=-1)                    # (B, S, H, W)
        else:  # 'L1'
            per_pixel = diff.abs().sum(dim=-1)
        per_pixel = check_and_fix_inf_nan(per_pixel, "loss_depth2pcd_raw")

        # Build dense values/mask for the shared vectorized per-frame quantile
        # reduction below. Invalid entries stay masked rather than compacted, so
        # no Python loop or ragged gather is required.
        d2pcd_values = per_pixel
        d2pcd_mask = valid & torch.isfinite(d2pcd_values)
        if use_conf:
            conf_f = conf.float()
            d2pcd_values = (
                self.gamma * d2pcd_values * conf_f
                - self.alpha * torch.log(conf_f.clamp_min(1e-6))
            )
            d2pcd_values = check_and_fix_inf_nan(
                d2pcd_values, "loss_depth2pcd_conf"
            )

        # ---- Optional Point Gradient Matching loss on the unprojected pcd ----
        if self.enable_pgm_loss:
            # Use the *camera-frame* depth (gt and the depth used to
            # unproject) as the scale reference, NOT the world-frame z of
            # ``pts_world`` -- world z is meaningless w.r.t. the camera and
            # frequently crosses zero, which is the actual root cause of the
            # explosive PGM values observed in training.
            gt_depth_for_pgm = gts.get('depthmap', None)
            pred_depth_cam = depth          # camera-frame depth used to unproject (gt or pred)
            if self.pgm_gradient_checkpoint:
                # Memory-saving path for very long sequences: reduce PGM in
                # activation-checkpointed temporal chunks and recompute those
                # chunks during backward.
                pgm_loss = self._point_gradient_matching_loss_chunked(
                    pts_world, gt_pts, valid,
                    pred_depth_cam=pred_depth_cam,
                    gt_depth_cam=gt_depth_for_pgm,
                    depth_min=self.pgm_depth_min,
                    chunk_frames=self.pgm_chunk_frames,
                    reduction_group=reduction_group,
                    valid_pixel_count=valid_pixel_count,
                )
                if reduction_group is None:
                    d2pcd_loss = batched_masked_per_frame_quantile_mean(
                        [(d2pcd_values, d2pcd_mask)], self.valid_range
                    )[0] * weight
                else:
                    d2pcd_sums, d2pcd_counts = (
                        batched_masked_per_frame_quantile_stats(
                            [(d2pcd_values, d2pcd_mask)], self.valid_range
                        )
                    )
                    d2pcd_loss = distributed_mean_from_local_sum(
                        d2pcd_sums[0] * weight,
                        d2pcd_counts[0],
                        reduction_group,
                        average_gradients_across_group=False,
                        local_gate_count=valid_pixel_count,
                        min_count=100,
                    )
            else:
                # Throughput path used before PGM temporal checkpointing:
                # reduce d2pcd and both PGM axes together. This avoids building
                # duplicate nanquantile/mask reduction graphs.
                pgm_pairs = self._point_gradient_matching_values(
                    pts_world, gt_pts, valid,
                    pred_depth_cam=pred_depth_cam,
                    gt_depth_cam=gt_depth_for_pgm,
                    depth_min=self.pgm_depth_min,
                )
                pairs = [(d2pcd_values, d2pcd_mask)] + pgm_pairs
                if reduction_group is None:
                    reduced = batched_masked_per_frame_quantile_mean(
                        pairs, self.valid_range
                    )
                else:
                    reduced_sums, reduced_counts = (
                        batched_masked_per_frame_quantile_stats(
                            pairs, self.valid_range
                        )
                    )
                    reduced = torch.stack([
                        distributed_mean_from_local_sum(
                            reduced_sums[index],
                            reduced_counts[index],
                            reduction_group,
                            average_gradients_across_group=False,
                            local_gate_count=valid_pixel_count,
                            min_count=100,
                        )
                        for index in range(reduced_sums.numel())
                    ])
                d2pcd_loss = reduced[0] * weight
                pgm_loss = reduced[1:].mean()
            pgm_loss = pgm_loss * self.pgm_loss_weight
        else:
            if reduction_group is None:
                d2pcd_loss = batched_masked_per_frame_quantile_mean(
                    [(d2pcd_values, d2pcd_mask)], self.valid_range
                )[0] * weight
            else:
                d2pcd_sums, d2pcd_counts = batched_masked_per_frame_quantile_stats(
                    [(d2pcd_values, d2pcd_mask)], self.valid_range
                )
                d2pcd_loss = distributed_mean_from_local_sum(
                    d2pcd_sums[0] * weight,
                    d2pcd_counts[0],
                    reduction_group,
                    average_gradients_across_group=False,
                    local_gate_count=valid_pixel_count,
                    min_count=100,
                )
            pgm_loss = d2pcd_loss * 0.0

        if reduction_group is None:
            enough_valid = (valid_pixel_count >= 100).to(d2pcd_loss.dtype)
            d2pcd_loss = d2pcd_loss * enough_valid
            pgm_loss = pgm_loss * enough_valid

        return d2pcd_loss, pgm_loss

    def _point_gradient_matching_loss_chunked(
        self,
        pred,
        gt,
        valid,
        pred_depth_cam,
        gt_depth_cam,
        depth_min,
        chunk_frames,
        reduction_group=None,
        valid_pixel_count=None,
    ):
        """Memory-bounded PGM reduction over temporal chunks.

        The original implementation materialized horizontal and vertical PGM
        values for the complete sequence before reducing them. At 320 frames,
        the two scalar value maps plus the temporary three-channel gradients
        create a large FP32 peak while all model activations are still live.

        Quantile filtering is per temporal frame, so reducing frame chunks and
        combining their sums/counts produces the same axis-wise frame mean.
        Non-reentrant activation checkpointing keeps only each chunk's scalar
        reductions for backward and recomputes its dense gradients as needed.
        """
        from torch.utils.checkpoint import checkpoint

        seq_len = pred.shape[1]
        axis_sums = [pred.sum() * 0.0, pred.sum() * 0.0]
        axis_counts = [
            torch.zeros((), device=pred.device, dtype=torch.long),
            torch.zeros((), device=pred.device, dtype=torch.long),
        ]

        def reduce_chunk(pred_c, gt_c, valid_c, pred_depth_c, gt_depth_c):
            pairs = self._point_gradient_matching_values(
                pred_c,
                gt_c,
                valid_c,
                pred_depth_cam=pred_depth_c,
                gt_depth_cam=gt_depth_c,
                depth_min=depth_min,
            )
            # Reduce both spatial axes together. The reducer remains
            # memory-bounded along the temporal axis, while sharing one Python
            # call and one common reduction schedule for horizontal/vertical
            # PGM instead of dispatching it separately per axis.
            chunk_means = batched_masked_per_frame_quantile_mean(
                pairs, self.valid_range
            )
            outputs = []
            for chunk_mean, (_, mask) in zip(chunk_means, pairs):
                # The shared reducer averages equally over temporal frames that
                # contain at least one selected value. Quantile fallback never
                # turns a non-empty input row into an empty selected row, so
                # this mask gives the exact denominator used by the reducer.
                frame_count = (
                    mask.transpose(0, 1)
                    .reshape(mask.shape[1], -1)
                    .any(dim=1)
                    .sum()
                )
                outputs.extend(
                    [chunk_mean * frame_count.to(chunk_mean.dtype), frame_count]
                )
            return tuple(outputs)

        use_checkpoint = (
            self.pgm_gradient_checkpoint
            and torch.is_grad_enabled()
            and pred.requires_grad
        )
        for start in range(0, seq_len, chunk_frames):
            end = min(start + chunk_frames, seq_len)
            args = (
                pred[:, start:end],
                gt[:, start:end],
                valid[:, start:end],
                pred_depth_cam[:, start:end],
                gt_depth_cam[:, start:end],
            )
            if use_checkpoint:
                chunk_outputs = checkpoint(
                    reduce_chunk, *args, use_reentrant=False
                )
            else:
                chunk_outputs = reduce_chunk(*args)

            for axis in range(2):
                axis_sums[axis] = axis_sums[axis] + chunk_outputs[2 * axis]
                axis_counts[axis] = (
                    axis_counts[axis] + chunk_outputs[2 * axis + 1]
                )

        axis_sums = torch.stack(axis_sums)
        axis_counts = torch.stack(axis_counts)
        gate_count = (
            axis_counts
            if valid_pixel_count is None
            else valid_pixel_count.expand_as(axis_counts)
        )
        axis_means = distributed_mean_from_local_sum(
            axis_sums,
            axis_counts,
            reduction_group,
            average_gradients_across_group=False,
            local_gate_count=gate_count,
            min_count=100 if valid_pixel_count is not None else 1,
        )
        return axis_means.mean()

    @staticmethod
    def _point_gradient_matching_values(
        pred, gt, valid,
        pred_depth_cam=None, gt_depth_cam=None,
        depth_min=0.05,
    ):
        """Point gradient matching loss on unprojected world-space points.

        Computes finite-difference gradients along image H/W axes for both
        predicted and GT 3D points, normalised by the *camera-frame* depth
        (so the loss is scale-invariant w.r.t. distance to the camera) and
        penalises the L2 norm of their difference under the valid mask.

        Why not use ``pred[..., 2]`` (i.e. the world-frame z) as the scale
        reference?  Because ``pred`` lives in the world frame: its z is the
        world-up coordinate, not the distance to the camera.  It frequently
        crosses zero (e.g. ground points when the camera looks down) which
        causes the normaliser to blow up and the loss to explode.  We must
        therefore pass the *camera-frame depth maps* in explicitly.

        Pixels whose camera-frame depth is below ``depth_min`` (or non-
        positive) are excluded from the pair mask, so that very-close or
        slightly-negative predicted depths do not dominate the loss.

        Args:
            pred:  predicted points (world frame), shape ``(B, S, H, W, 3)``.
            gt:    ground-truth points (world frame), same shape.
            valid: valid mask, shape ``(B, S, H, W)`` (bool).
            pred_depth_cam: camera-frame depth used to unproject ``pred``,
                shape ``(B, S, H, W)``.
            gt_depth_cam: ground-truth camera-frame depth, shape
                ``(B, S, H, W)``.
            depth_min: per-pixel minimum camera-frame depth (meters).

        Returns:
            Two ``(values, mask)`` pairs for horizontal and vertical PGM.
            Quantile filtering/reduction is shared with depth2pcd by the caller.
        """
        assert pred.dim() == 5 and pred.shape[-1] == 3, f"pred shape {pred.shape}"
        assert gt.shape == pred.shape, f"gt shape {gt.shape} vs pred {pred.shape}"
        assert valid.shape == pred.shape[:-1], (
            f"valid shape {valid.shape} vs pred {pred.shape}"
        )
        assert pred_depth_cam is not None and gt_depth_cam is not None, (
            "PGM requires camera-frame depth maps for scale normalisation"
        )
        assert pred_depth_cam.shape == valid.shape, (
            f"pred_depth_cam {pred_depth_cam.shape} vs valid {valid.shape}"
        )
        assert gt_depth_cam.shape == valid.shape, (
            f"gt_depth_cam {gt_depth_cam.shape} vs valid {valid.shape}"
        )
        pdc = pred_depth_cam.to(pred.dtype)
        gdc = gt_depth_cam.to(pred.dtype)

        # Per-pixel mask: original valid AND both depths above ``depth_min``.
        # This single mask is then carried into the gradient pair stage.
        depth_ok = (pdc > depth_min) & (gdc > depth_min)             # (B, S, H, W)
        valid_full = valid & depth_ok                                # (B, S, H, W)

        # ---- Horizontal gradients (along W, dim=3) ----
        p0_w = pred[:, :, :, :-1, :]    # (B, S, H, W-1, 3)
        p1_w = pred[:, :, :, 1:,  :]
        g0_w = gt[:, :, :, :-1, :]
        g1_w = gt[:, :, :, 1:,  :]
        zp0_w = pdc[:, :, :, :-1]       # (B, S, H, W-1)
        zp1_w = pdc[:, :, :, 1:]
        zg0_w = gdc[:, :, :, :-1]
        zg1_w = gdc[:, :, :, 1:]
        v0_w = valid_full[:, :, :, :-1]
        v1_w = valid_full[:, :, :, 1:]

        # ---- Vertical gradients (along H, dim=2) ----
        p0_h = pred[:, :, :-1, :, :]    # (B, S, H-1, W, 3)
        p1_h = pred[:, :, 1:,  :, :]
        g0_h = gt[:, :, :-1, :, :]
        g1_h = gt[:, :, 1:,  :, :]
        zp0_h = pdc[:, :, :-1, :]       # (B, S, H-1, W)
        zp1_h = pdc[:, :, 1:,  :]
        zg0_h = gdc[:, :, :-1, :]
        zg1_h = gdc[:, :, 1:,  :]
        v0_h = valid_full[:, :, :-1, :]
        v1_h = valid_full[:, :, 1:,  :]

        def pair_values(p0, p1, g0, g1, zp0, zp1, zg0, zg1, v0, v1):
            valid_pair = v0 & v1
            min_depth_pred = torch.minimum(zp0, zp1).clamp(min=depth_min)
            min_depth_gt = torch.minimum(zg0, zg1).clamp(min=depth_min)
            pred_grad = (p1 - p0) / min_depth_pred.unsqueeze(-1)
            gt_grad = (g1 - g0) / min_depth_gt.unsqueeze(-1)
            per_pix = torch.norm(pred_grad - gt_grad, dim=-1)
            finite = torch.isfinite(per_pix)
            return torch.where(
                finite, per_pix, torch.zeros_like(per_pix)
            ), valid_pair & finite

        values_w, mask_w = pair_values(
            p0_w, p1_w, g0_w, g1_w, zp0_w, zp1_w, zg0_w, zg1_w, v0_w, v1_w
        )
        values_h, mask_h = pair_values(
            p0_h, p1_h, g0_h, g1_h, zp0_h, zp1_h, zg0_h, zg1_h, v0_h, v1_h
        )
        return [(values_w, mask_w), (values_h, mask_h)]

    @property
    def name(self):
        return f"DepthLoss"
