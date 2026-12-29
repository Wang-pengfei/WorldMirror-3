"""WorldMirror3 model."""
from contextlib import nullcontext
from typing import Dict, Optional, Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F
from worldmirror3.models.visual_transformer import VisualGeometryTransformer
from worldmirror3.models.heads.camera_head import CameraHead
from worldmirror3.models.heads.dense_head import DPTHead
from worldmirror3.models.heads.lowres_depth_probe import LowResDepthProbe
from wm_common.utils.camera import extrinsics_to_vector, vector_to_camera_matrices
from worldmirror3.models.utils.priors import normalize_depth, normalize_poses


class WorldMirror(nn.Module):
    """WorldMirror3: predict depth, confidence and cameras from an image sequence.

    Serialized attention reorders patch tokens along space-filling curves built
    from the 3D points of intermediate camera and depth predictions.
    ``backbone_style``, ``dpt_upsample_style``, ``cam_head_style`` and
    ``depth_aux_style`` name the only supported variants and are kept for
    config compatibility.
    """

    def __init__(self, img_size=512, patch_size=16, embed_dim=1024, depth=24, num_heads=16, mlp_ratio=4.0, num_register_tokens=16, enable_cond=True, enable_cam=True, enable_depth=True, extra_cam_token_idxs=None, enable_depth_aux: bool = False, depth_aux_layer_idxs: Optional[Sequence[int]] = None, depth_aux_style: str = 'lowres_probe', enable_serial_attn: bool = False, serial_layers: Sequence[int] = (), serial_update_layers: Sequence[int] = (15, 19), serial_patch_size=512, serial_replaces_inter_frame: bool = True, serial_orders: Sequence[str] = ('z', 'z-trans', 'hilbert', 'hilbert-trans'), serial_depth: int = 16, serial_include_prefix_kv: bool = False, serial_register_see_patch: bool = False, serial_prefix_kv_scope: str = 'all', serial_rotate_per_layer: bool = False, backbone_style: str = 'dinov3', dpt_upsample_style: str = 'deconv', cam_head_style: str = 'straight', separate_camera_condition_tokens: bool = False, intr_cond_dim: int = 4, aggregator_register_attention_block_indices: Optional[Sequence[int]] = None, aggregator_register_attn_mode: str = 'register', aggregator_ds4_conv_kernel: Sequence[int] = (2, 2), patch_encoder_gradient_checkpoint: bool = False, gradient_checkpoint: bool = False, serial_gradient_checkpoint: bool = False):
        super().__init__()
        self.intermediate_layer_idx = {12: [2, 5, 8, 11], 24: [4, 11, 17, 23], 40: [9, 19, 29, 39]}
        self.patch_size = patch_size
        self.depth = depth
        self.num_register_tokens = num_register_tokens
        self.enable_cam = enable_cam
        self.enable_depth = enable_depth
        self.enable_bf16 = False
        self.extra_cam_token_idxs = extra_cam_token_idxs
        self.enable_depth_aux = enable_depth_aux
        self.depth_aux_layer_idxs = [int(i)
                                     for i in depth_aux_layer_idxs] if depth_aux_layer_idxs else []
        self._current_views = None
        self.enable_serial_attn = bool(enable_serial_attn)
        self.serial_layers = tuple(sorted({int(i) for i in serial_layers}))
        self.serial_update_layers = tuple(sorted({int(i) for i in serial_update_layers}))
        if isinstance(serial_patch_size, (int, float)):
            window = int(serial_patch_size)
            self._serial_ps_by_update_layer = {int(i): window for i in self.serial_update_layers}
        elif isinstance(serial_patch_size, dict):
            self._serial_ps_by_update_layer = {int(k): int(v) for k, v in serial_patch_size.items()}
            missing = [i for i in self.serial_update_layers if i not in self._serial_ps_by_update_layer]
            if missing:
                raise ValueError(
                    f'serial_patch_size dict missing entries for update layers {missing}; got keys {sorted(self._serial_ps_by_update_layer.keys())}.')
        else:
            windows = [int(v) for v in serial_patch_size]
            if len(windows) != len(self.serial_update_layers):
                raise ValueError(
                    f'serial_patch_size sequence length {len(windows)} != number of serial_update_layers ({len(self.serial_update_layers)}). Provide one window size per update layer (sorted asc).')
            self._serial_ps_by_update_layer = {
                int(i): windows[j] for j, i in enumerate(self.serial_update_layers)}
        self.serial_patch_size = max(self._serial_ps_by_update_layer.values(), default=0)
        self.serial_replaces_inter_frame = bool(serial_replaces_inter_frame)
        self.serial_rotate_per_layer = bool(serial_rotate_per_layer)
        valid_orders = {'z', 'z-trans', 'hilbert', 'hilbert-trans'}
        self._serial_orders = [str(o) for o in serial_orders]
        for order in self._serial_orders:
            if order not in valid_orders:
                raise ValueError(f"serial_orders entry '{order}' not in {sorted(valid_orders)}.")
        if self.enable_serial_attn and len(self._serial_orders) == 0:
            raise ValueError('enable_serial_attn=True but serial_orders is empty.')
        self.serial_depth = int(serial_depth)
        self.serial_include_prefix_kv = bool(serial_include_prefix_kv)
        self.serial_register_see_patch = bool(serial_register_see_patch)
        valid_prefix_kv_scopes = ('all', 'camera_ray', 'camera_only')
        if serial_prefix_kv_scope not in valid_prefix_kv_scopes:
            raise ValueError(
                f'serial_prefix_kv_scope must be one of {valid_prefix_kv_scopes}, got {serial_prefix_kv_scope!r}')
        self.serial_prefix_kv_scope = str(serial_prefix_kv_scope)
        self.backbone_style = backbone_style
        self.separate_camera_condition_tokens = bool(separate_camera_condition_tokens)
        if self.separate_camera_condition_tokens and (not enable_cond):
            raise ValueError('separate_camera_condition_tokens=True requires enable_cond=True.')
        self.aggregator_register_attn_mode = str(aggregator_register_attn_mode)
        self.aggregator_ds4_conv_kernel = (
            int(aggregator_ds4_conv_kernel[0]), int(aggregator_ds4_conv_kernel[1]))
        dpt_layers = set((int(i) for i in self.intermediate_layer_idx[depth]))
        geometry_layers = set((int(i) for i in self.depth_aux_layer_idxs))
        if extra_cam_token_idxs is not None:
            geometry_layers.update((int(i) for i in extra_cam_token_idxs))
        cached_layer_indices = tuple(sorted(dpt_layers | geometry_layers))
        agg_kwargs: Dict[str, object] = {'cached_layer_indices': cached_layer_indices, 'eval_keep_cached_indices': tuple(sorted(
            dpt_layers)), 'register_attn_mode': self.aggregator_register_attn_mode, 'ds4_conv_kernel': self.aggregator_ds4_conv_kernel}
        if aggregator_register_attention_block_indices is not None:
            agg_kwargs['register_attention_block_indices'] = tuple(
                aggregator_register_attention_block_indices)
        self.intr_cond_dim = int(intr_cond_dim)
        self.visual_geometry_transformer = VisualGeometryTransformer(patch_size=patch_size, embed_dim=embed_dim, depth=depth, num_heads=num_heads, mlp_ratio=mlp_ratio, num_register_tokens=num_register_tokens, extra_cam_token_idxs=extra_cam_token_idxs, enable_cond=enable_cond, cond_methods=('token', 'pow3r', 'token'), img_size=img_size, enable_serial_attn=self.enable_serial_attn, serial_layers=self.serial_layers, serial_update_layers=self.serial_update_layers, serial_patch_size=dict(
            self._serial_ps_by_update_layer), serial_include_prefix_kv=self.serial_include_prefix_kv, serial_register_see_patch=self.serial_register_see_patch, serial_prefix_kv_scope=self.serial_prefix_kv_scope, serial_replaces_inter_frame=self.serial_replaces_inter_frame, separate_camera_condition_tokens=self.separate_camera_condition_tokens, intr_cond_dim=self.intr_cond_dim, patch_encoder_gradient_checkpoint=patch_encoder_gradient_checkpoint, gradient_checkpoint=gradient_checkpoint, serial_gradient_checkpoint=serial_gradient_checkpoint, **agg_kwargs)
        self._init_heads(embed_dim, patch_size, gradient_checkpoint)
        self._setup_serial_geometry(embed_dim, num_heads, patch_size)

    def _init_heads(self, dim, patch_size, gradient_checkpoint):
        """Build the camera head, the full-resolution depth head and low-resolution depth probes."""
        indices = list(self.intermediate_layer_idx[self.depth])
        if self.enable_cam:
            self.cam_head = CameraHead(
                dim_in=2 * dim, patch_start_idx=self.visual_geometry_transformer.patch_token_start)
        if self.enable_depth:
            self.depth_head = DPTHead(dim_in=2 * dim, output_dim=2, patch_size=patch_size,
                                      activation='exp+expp1', intermediate_layer_idx=indices,
                                      gradient_checkpoint=gradient_checkpoint)
            if self.enable_depth_aux and self.depth_aux_layer_idxs:
                self.depth_head_aux = nn.ModuleDict({f'l{idx}': LowResDepthProbe(
                    dim_in=2 * dim, patch_size=patch_size, layer_idx=idx) for idx in self.depth_aux_layer_idxs})

    def _setup_serial_geometry(self, embed_dim, num_heads, patch_size):
        """Register the camera/depth provider required by serialized attention."""
        if not self.enable_serial_attn:
            return
        if not (self.enable_cam and self.extra_cam_token_idxs):
            raise ValueError(
                'Serial attention requires enable_cam=True together with per-layer aux camera predictions: extra_cam_token_idxs must identify the intermediate camera queries.')
        if not (self.enable_depth and self.enable_depth_aux):
            raise ValueError(
                'Serial attention requires enable_depth=True and enable_depth_aux=True (per-layer aux depth heads).')
        cam_idxs = {int(i) for i in self.extra_cam_token_idxs or []}
        dep_idxs = {int(i) for i in self.depth_aux_layer_idxs or []}
        for layer in self.serial_update_layers:
            if layer not in cam_idxs:
                raise ValueError(
                    f'serial update layer {layer} must be in extra_cam_token_idxs {sorted(cam_idxs)} so its aux camera head exists.')
            if layer not in dep_idxs:
                raise ValueError(
                    f'serial update layer {layer} must be in depth_aux_layer_idxs {sorted(dep_idxs)} so its aux depth head exists.')
        self._geometry_patch_size = int(patch_size)
        if len(self.serial_layers) == 0:
            raise ValueError('enable_serial_attn=True but serial_layers is empty.')
        self.visual_geometry_transformer.set_serial_provider(self._serial_provider)

    def _run_depth_aux_head(self, idx, token_list, images, patch_start_idx):
        """Decode low-resolution depth for aggregator layer ``idx``."""
        out = self.depth_head_aux[f'l{idx}'](
            token_list, images=images, patch_start_idx=patch_start_idx)
        return (out[0], out[1])

    @staticmethod
    def _depth_to_patch_grid(depth, ph, pw):
        """Reduce an aux depth prediction to the patch grid ``[B, F, ph, pw]``."""
        if depth.dim() == 5:
            depth = depth[..., 0]
        B, F, h, w = depth.shape
        if (h, w) != (ph, pw):
            d = depth.reshape(B * F, 1, h, w)
            d = torch.nn.functional.adaptive_avg_pool2d(d, (ph, pw))
            depth = d.reshape(B, F, ph, pw)
        return depth

    def _compute_layer_geometry(self, payload, images_5d, patch_grid, block_idx, frame_tokens=None,
                                tokens=None, camera_cache=None, shard=None):
        """Back-project intermediate camera and depth predictions to per-patch world points."""
        from wm_common.utils.camera import closed_form_inverse_se3
        from worldmirror3.models.utils.geometry import depth_to_world_coords_points
        idx = int(block_idx)
        ph, pw = (int(patch_grid[0]), int(patch_grid[1]))
        if payload is not None:
            B, F, N, _ = payload.shape
        else:
            if frame_tokens is None or tokens is None:
                raise RuntimeError(
                    '_compute_layer_geometry needs payload or both frame_tokens and tokens')
            B, F, N, _ = frame_tokens.shape
        patch_start = int(self.visual_geometry_transformer.patch_token_start)
        n_patch = ph * pw
        H = int(images_5d.shape[-2])
        W = int(images_5d.shape[-1])
        if payload is not None:
            prefix = payload[:, :, :patch_start]
            if prefix.dtype != torch.float32:
                prefix = prefix.float()
        else:
            prefix = torch.cat([frame_tokens[:, :, :patch_start],
                               tokens[:, :, :patch_start]], dim=-1)
            if prefix.dtype != torch.float32:
                prefix = prefix.float()
        if shard is not None:
            prefix = shard.gather(prefix)
        # Only camera supervision keeps this graph. Routing itself is discrete.
        cam_out = self.cam_head([prefix], extra_cam_tokens=None)[-1]
        if camera_cache is not None:
            camera_cache[idx] = cam_out
        pose_enc = cam_out.detach()
        layer_tokens = [None] * (idx + 1)
        depth_frame_chunk = 8

        def _run_depth_on_tokens(tokens_at_layer, images_chunk):
            layer_tokens[idx] = tokens_at_layer
            return self._run_depth_aux_head(idx, layer_tokens, images_chunk, patch_start)
        if payload is not None:
            with torch.no_grad():
                depth_pred, _ = _run_depth_on_tokens(payload, images_5d)
        else:
            depths = []
            for s in range(0, F, depth_frame_chunk):
                e = min(s + depth_frame_chunk, F)
                chunk_payload = torch.cat([frame_tokens[:, s:e], tokens[:, s:e]], dim=-1)
                with torch.no_grad():
                    d, _ = _run_depth_on_tokens(chunk_payload, images_5d[:, s:e])
                depths.append(d)
            depth_pred = torch.cat(depths, dim=1)
        with torch.no_grad():
            depth = self._depth_to_patch_grid(depth_pred.detach(), ph, pw)
            if shard is not None:
                # Reproduce the full scene's routing without gathering patch features.
                depth = shard.gather(depth)
                F = shard.frames
            flat_pose = pose_enc.reshape(B * F, 9)
            ext_w2c, intr = vector_to_camera_matrices(flat_pose, image_hw=(H, W), build_intr=True)
            pad = torch.zeros_like(ext_w2c[..., :1, :])
            pad[..., 0, 3] = 1.0
            w2c_4x4 = torch.cat([ext_w2c, pad], dim=-2)
            c2w = closed_form_inverse_se3(w2c_4x4)
            ps = self._geometry_patch_size
            K = intr.clone()
            K[:, 0, 0] = K[:, 0, 0] / ps
            K[:, 1, 1] = K[:, 1, 1] / ps
            K[:, 0, 2] = K[:, 0, 2] / ps
            K[:, 1, 2] = K[:, 1, 2] / ps
            depth_flat = depth.reshape(B * F, ph, pw)
            world_xyz, _, valid = depth_to_world_coords_points(depth_flat, c2w, K)
            if world_xyz is None:
                return None
            world_xyz = world_xyz.reshape(B, F, n_patch, 3)
            valid = valid.reshape(B, F, n_patch)
            K_norm = K.clone()
            K_norm[:, 0, 0] = K_norm[:, 0, 0] / pw
            K_norm[:, 1, 1] = K_norm[:, 1, 1] / ph
            K_norm[:, 0, 2] = K_norm[:, 0, 2] / pw
            K_norm[:, 1, 2] = K_norm[:, 1, 2] / ph
        return {'world_xyz': world_xyz, 'valid': valid, 'c2w': c2w.reshape(B, F, 4, 4), 'intr_norm': K_norm.reshape(B, F, 3, 3), 'B': B, 'F': F, 'N': N, 'n_patch': n_patch, 'ph': ph, 'pw': pw, 'patch_start': patch_start}

    def _serial_provider(self, payload, images_5d, patch_grid, block_idx, frame_tokens=None,
                         tokens=None, camera_cache=None, shard=None):
        """Build space-filling-curve orders of the patch tokens from layer ``block_idx``.

        Returns a list of ``(order, inverse)`` index pairs, one per curve, or
        ``None`` when no geometry is available.
        """
        from worldmirror3.models.layers.serialization import encode as sfc_encode
        ctx = torch.no_grad() if camera_cache is None else nullcontext()
        with ctx, torch.amp.autocast(images_5d.device.type, enabled=False):
            geometry = self._compute_layer_geometry(
                payload, images_5d, patch_grid, block_idx, frame_tokens=frame_tokens, tokens=tokens,
                camera_cache=camera_cache, shard=shard)
            if geometry is None:
                return None
            B, F, n_patch = (geometry['B'], geometry['F'], geometry['n_patch'])
            world_xyz = geometry['world_xyz']
            valid_bfn = geometry.get('valid', None)
            M = F * n_patch
            xyz = world_xyz.reshape(B, M, 3).float()
            finite = torch.isfinite(xyz).all(dim=-1)
            if valid_bfn is not None:
                valid_flat = valid_bfn.reshape(B, M) & finite
            else:
                valid_flat = finite
            orders = self._serial_orders
            if self.serial_rotate_per_layer:
                curves = list(orders)
            else:
                try:
                    seg_pos = self.serial_update_layers.index(int(block_idx))
                except ValueError:
                    seg_pos = 0
                curves = [orders[seg_pos % len(orders)]]
            depth_bits = int(self.serial_depth)
            grid = (1 << depth_bits) - 1
            grid_coords = []
            for b in range(B):
                pts = xyz[b]
                if valid_flat is not None and bool(valid_flat[b].any()):
                    vpts = pts[valid_flat[b]]
                    pmin = vpts.amin(dim=0, keepdim=True)
                    pmax = vpts.amax(dim=0, keepdim=True)
                else:
                    pmin = pts.amin(dim=0, keepdim=True)
                    pmax = pts.amax(dim=0, keepdim=True)
                scale = (pmax - pmin).clamp(min=1e-06)
                grid_coord = ((pts - pmin) / scale * grid).floor().long().clamp(0, grid)
                grid_coords.append(grid_coord)
            results = []
            for curve in curves:
                order_list, inverse_list = ([], [])
                for b in range(B):
                    code = sfc_encode(grid_coords[b], batch=None, depth=depth_bits, order=curve)
                    o = torch.argsort(code)
                    inv = torch.empty_like(o)
                    inv.scatter_(0, o, torch.arange(M, device=o.device))
                    order_list.append(o)
                    inverse_list.append(inv)
                order = torch.stack(order_list, dim=0).long()
                inverse = torch.stack(inverse_list, dim=0).long()
                results.append((order, inverse))
        return results

    def _extract_priors(self, views: Dict[str, torch.Tensor], cond_flags: Sequence[int]):
        """Build normalized ``(depth_prior, ray_prior, pose_prior)`` tensors when requested."""
        imgs = views['img'] if 'img' in views else views['images']
        _, _, _, h, w = imgs.shape
        depths = rays = poses = None
        if cond_flags[0] == 1 and 'camera_poses' in views:
            extrinsics = normalize_poses(views['camera_poses'][:, :, :3])
            poses = extrinsics_to_vector(extrinsics)[:, :, :7]
        if cond_flags[1] == 1 and 'depthmap' in views:
            depths_raw = views['depthmap']
            if depths_raw.shape[-2:] != (h, w):
                depths_raw = F.interpolate(depths_raw, size=(h, w), mode='bilinear', align_corners=False)
            depths = normalize_depth(depths_raw)
        if cond_flags[2] == 1 and 'camera_intrs' in views:
            intr = views['camera_intrs'][:, :, :3, :3]
            fx, fy = intr[:, :, 0, 0] / w, intr[:, :, 1, 1] / h
            cx, cy = intr[:, :, 0, 2] / w, intr[:, :, 1, 2] / h
            if self.intr_cond_dim == 2:
                rays = torch.stack([fx, fy], dim=-1)
            else:
                rays = torch.stack([fx, fy, cx, cy], dim=-1)
        return (depths, rays, poses)

    def forward(self, views: Dict[str, torch.Tensor], cond_flags=None, is_inference: Optional[bool] = None,
                parallel=None):
        """Predict depth, confidence and cameras from an image sequence.

        During training or validation (``is_inference=False``), the
        output dict additionally includes ``camera_params``, ``extra_camera_params``
        and intermediate ``depth_aux_l{idx}`` / ``depth_aux_l{idx}_conf`` predictions
        for multi-layer supervision.
        """
        if is_inference is None:
            is_inference = not self.training
        ctx = torch.no_grad() if is_inference else nullcontext()
        with ctx:
            imgs = views['img'] if 'img' in views else views['images']
            shard = parallel.shard(imgs.shape[1]) if parallel is not None else None
            # Keep the shared head predictions local to this forward, never on the module.
            camera_cache = {} if self.training and self.enable_serial_attn and torch.is_grad_enabled() else None
            priors = None
            if cond_flags is not None and any(cond_flags):
                priors = self._extract_priors(views, cond_flags)
            token_list, patch_start_idx = self.visual_geometry_transformer(
                imgs, priors=priors, cond_flags=cond_flags, return_aux=not is_inference,
                camera_cache=camera_cache, shard=shard,
            )
            extra = self.visual_geometry_transformer._extra_cam_tokens
            self.visual_geometry_transformer._extra_cam_tokens = None
            with torch.amp.autocast(imgs.device.type, enabled=False):
                reuse = camera_cache and all(i in camera_cache for i in self.extra_cam_token_idxs)
                camera_tokens = token_list
                if shard is not None:
                    # Cameras attend across the scene. All depth heads remain local.
                    imgs = shard.split(imgs)
                    camera_tokens = [shard.gather(token_list[-1][:, :, :patch_start_idx])]
                    if extra and not reuse:
                        extra = [shard.gather(t) for t in extra]
                last = self.cam_head(camera_tokens, extra_cam_tokens=None if reuse else extra)[-1]
                if isinstance(last, dict):
                    camera_params = last['primary']
                    extra_camera_params = last['extra']
                else:
                    camera_params = last
                    extra_camera_params = torch.stack(
                        [camera_cache[i] for i in self.extra_cam_token_idxs]
                    ) if reuse else None
                poses, intrinsics = self.transform_camera_vector(
                    camera_params, imgs.shape[-2], imgs.shape[-1]
                )
                depth, confidence = self.depth_head(
                    token_list, images=imgs, patch_start_idx=patch_start_idx, frames_chunk_size=8
                )
                if shard is not None:
                    depth, confidence = shard.gather(depth), shard.gather(confidence)
                outputs = {
                    'depth': depth,
                    'depth_conf': confidence,
                    'camera_poses': poses,
                    'camera_intrs': intrinsics,
                }
                if not is_inference:
                    outputs['camera_params'] = camera_params
                    if extra_camera_params is not None:
                        outputs['extra_camera_params'] = extra_camera_params
                    if self.enable_depth_aux and self.depth_aux_layer_idxs:
                        for idx in self.depth_aux_layer_idxs:
                            d_aux, c_aux = self._run_depth_aux_head(
                                idx, token_list, imgs, patch_start_idx
                            )
                            if shard is not None:
                                d_aux, c_aux = shard.gather(d_aux), shard.gather(c_aux)
                            outputs[f'depth_aux_l{idx}'] = d_aux
                            outputs[f'depth_aux_l{idx}_conf'] = c_aux
            return outputs

    def transform_camera_vector(self, camera_params, h, w):
        """Convert camera parameter vector to c2w and intrinsic matrices."""
        ext_mat, int_mat = vector_to_camera_matrices(camera_params, image_hw=(h, w))
        homo_row = torch.tensor([0, 0, 0, 1], device=ext_mat.device).view(1, 1, 1, 4)
        homo_row = homo_row.repeat(ext_mat.shape[0], ext_mat.shape[1], 1, 1)
        w2c_mat = torch.cat([ext_mat, homo_row], dim=2)
        try:
            c2w_mat = torch.linalg.inv(w2c_mat)
        except Exception as e:
            print(f'[WorldMirror] linalg.inv fallback to CPU: {e}')
            c2w_mat = torch.linalg.inv(w2c_mat.cpu()).to(camera_params.device)
        return (c2w_mat, int_mat)
