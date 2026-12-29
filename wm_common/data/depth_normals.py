"""Depth-derived camera normals shared by H5 preparation and supervision."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def point_map_to_normal(point_map, mask, eps=1e-6, intrinsics=None):
    """
    Convert 3D point map to surface normal vectors using cross products.

    Computes normals by taking cross products of neighboring point differences.
    Uses 4 different cross-product directions for robustness.

    Args:
        point_map: (B, H, W, 3) 3D points or (B, H, W, 1) depth map
        mask: (B, H, W) valid pixels (bool)
        eps: Epsilon for numerical stability in normalization
        intrinsics: (B, 3, 3) camera intrinsics for backprojecting depth

    Returns:
        normals: (4, B, H, W, 3) normal vectors for each of the 4 cross-product directions
        valids: (4, B, H, W) corresponding valid masks
    """
    with torch.amp.autocast('cuda', enabled=False):
        if point_map.shape[-1] == 1:
            B, H, W, _ = point_map.shape
            device = point_map.device
            dtype = point_map.dtype

            # Create pixel grid
            y, x = torch.meshgrid(torch.arange(H, device=device, dtype=dtype),
                                  torch.arange(W, device=device, dtype=dtype),
                                  indexing='ij')

            if intrinsics is not None:
                # Backproject depth to 3D points using intrinsics
                inv_K = torch.linalg.inv(intrinsics.to(torch.float32)).to(dtype)

                ones = torch.ones_like(x)
                pix_coords = torch.stack([x, y, ones], dim=-1) # [H, W, 3]
                pix_coords = pix_coords.view(1, H*W, 3).expand(B, -1, -1) # [B, HW, 3]

                # Transform to camera space rays: K^-1 * [u, v, 1]^T
                rays = torch.matmul(inv_K, pix_coords.transpose(1, 2)).transpose(1, 2) # [B, HW, 3]
                rays = rays.view(B, H, W, 3)

                # Points in camera space = depth * rays
                point_map = point_map * rays
            else:
                # Fallback to rough approximation (pixel coords as X, Y)
                point_map = torch.stack([x.expand(B, -1, -1), y.expand(B, -1, -1), point_map.squeeze(-1)], dim=-1)

        # Pad inputs to avoid boundary issues
        padded_mask = F.pad(mask, (1, 1, 1, 1), mode='constant', value=0)
        pts = F.pad(point_map.permute(0, 3, 1, 2), (1,1,1,1), mode='constant', value=0).permute(0, 2, 3, 1)

        # Get neighboring points for each pixel
        center = pts[:, 1:-1, 1:-1, :]   # B,H,W,3
        up     = pts[:, :-2,  1:-1, :]
        left   = pts[:, 1:-1, :-2 , :]
        down   = pts[:, 2:,   1:-1, :]
        right  = pts[:, 1:-1, 2:,   :]

        # Compute direction vectors from center to neighbors
        up_dir    = up    - center
        left_dir  = left  - center
        down_dir  = down  - center
        right_dir = right - center

        # Compute four cross products for different normal directions
        n1 = torch.cross(up_dir,   left_dir,  dim=-1)  # up x left
        n2 = torch.cross(left_dir, down_dir,  dim=-1)  # left x down
        n3 = torch.cross(down_dir, right_dir, dim=-1)  # down x right
        n4 = torch.cross(right_dir,up_dir,    dim=-1)  # right x up

        # Validity masks - require both direction pixels to be valid
        v1 = padded_mask[:, :-2,  1:-1] & padded_mask[:, 1:-1, 1:-1] & padded_mask[:, 1:-1, :-2]
        v2 = padded_mask[:, 1:-1, :-2 ] & padded_mask[:, 1:-1, 1:-1] & padded_mask[:, 2:,   1:-1]
        v3 = padded_mask[:, 2:,   1:-1] & padded_mask[:, 1:-1, 1:-1] & padded_mask[:, 1:-1, 2:]
        v4 = padded_mask[:, 1:-1, 2:  ] & padded_mask[:, 1:-1, 1:-1] & padded_mask[:, :-2,  1:-1]

        # Stack normals and validity masks
        normals = torch.stack([n1, n2, n3, n4], dim=0)  # shape [4, B, H, W, 3]
        valids  = torch.stack([v1, v2, v3, v4], dim=0)  # shape [4, B, H, W]

        # Normalize normal vectors
        normals = F.normalize(normals, p=2, dim=-1, eps=eps)

    return normals, valids


def robust_normal_from_xyz(xyz, masks):
    """
    Compute surface normals from xyz map using 4-quadrant cross products
    and robustly aggregating them to avoid smoothing over edges.

    Args:
        xyz: [B, H, W, 3]
        masks: [B, H, W]
    Returns:
        normals: [B, 3, H, W]
        valid: [B, 1, H, W]
    """
    B, H, W, C = xyz.shape
    # Get 4 normals for each pixel (up-left, left-down, etc)
    normals_4, valids_4 = point_map_to_normal(xyz, masks)
    # normals_4: [4, B, H, W, 3]
    # valids_4: [4, B, H, W]

    # Simple average of valid normals for now
    # (A more advanced version could check agreement between normals)

    sum_normals = torch.sum(normals_4 * valids_4.unsqueeze(-1), dim=0) # [B, H, W, 3]
    count_valids = torch.sum(valids_4, dim=0).unsqueeze(-1) # [B, H, W, 1]

    avg_normal = sum_normals / (count_valids + 1e-8)
    avg_normal = F.normalize(avg_normal, p=2, dim=-1) # Normalize

    valid_final = (count_valids > 0).float()

    # Re-orient normals to point towards camera if needed (usually z < 0)
    # But point_map_to_normal implementation doesn't strictly enforce orientation
    # relative to camera center, it just does cross product.
    # Standard convention is normal points to viewer.
    # Let's check dot product with view direction.
    # View direction is -xyz (if camera at 0).

    view_dir = -xyz
    dot = torch.sum(avg_normal * view_dir, dim=-1, keepdim=True)
    avg_normal = torch.where(dot < 0, -avg_normal, avg_normal)

    # Apply mask
    avg_normal = avg_normal * valid_final

    # Permute to [B, 3, H, W]
    return avg_normal.permute(0, 3, 1, 2).contiguous(), valid_final.permute(0, 3, 1, 2) > 0.5


class Depth2Normal(nn.Module):
    """Layer to compute surface normal from depth map
    """
    def __init__(self,):
        """
        Args:
            height (int): image height
            width (int): image width
        """
        super(Depth2Normal, self).__init__()
        self._xy_cache = {}  # cache pixel grids by (H, W, device)

    @torch.no_grad()
    def from_frame(self, depth, intrinsics):
        """Estimate camera normals at native resolution, before crop or resampling."""
        z = torch.as_tensor(depth, dtype=torch.float32)[None, None]
        k = torch.as_tensor(intrinsics, dtype=torch.float32)[None]
        normals, _ = self(z, k, z > 0, scale=1.0)
        return normals[0].permute(1, 2, 0).numpy()

    def init_img_coor(self, height, width, device="cuda"):
        """
        Args:
            height (int): image height
            width (int): image width
        """
        cache_key = (height, width, device)
        if cache_key in self._xy_cache:
            return self._xy_cache[cache_key]

        y, x = torch.meshgrid([torch.arange(0, height, dtype=torch.float32, device=device),
                               torch.arange(0, width, dtype=torch.float32, device=device)], indexing='ij')
        meshgrid = torch.stack((x, y))

        # generate homogeneous pixel coordinates
        ones = torch.ones((1, 1, height * width), device=device)
        xy = meshgrid.reshape(2, -1).unsqueeze(0)
        xy = torch.cat([xy, ones], 1)

        self._xy_cache[cache_key] = xy
        return xy

    def back_projection(self, depth, inv_K, xy, img_like_out=False, scale=1.0):
        """
        Args:
            depth (Nx1xHxW): depth map
            inv_K (Nx4x4): inverse camera intrinsics
            img_like_out (bool): if True, the output shape is Nx4xHxW; else Nx4x(HxW)
        Returns:
            points (Nx4x(HxW)): 3D points in homogeneous coordinates
        """
        B, C, H, W = depth.shape
        depth = depth.contiguous()

        points = torch.matmul(inv_K[:, :3, :3], xy)
        points = depth.view(depth.shape[0], 1, -1) * points
        depth_descale = points[:, 2:3, :] / scale
        points = torch.cat((points[:, 0:2, :], depth_descale), dim=1)
        #points = torch.cat([points, ones], 1)

        if img_like_out:
            points = points.reshape(depth.shape[0], 3, H, W)
        return points

    def forward(self, depth, intrinsics, masks, scale):
        """
        Args:
            depth (Nx1xHxW): depth map
            #inv_K (Nx4x4): inverse camera intrinsics
            intrinsics (Nx4x4): camera intrinsics
        Returns:
            normal (Nx3xHxW): normalized surface normal
            mask (Nx1xHxW): valid mask for surface normal
        """
        B, C, H, W = depth.shape
        xy = self.init_img_coor(height=H, width=W, device=depth.device)
        try:
            inv_K = intrinsics.inverse()
        except Exception:
            # 如果触发 cusolver 错误
            # print(f"Error in transform_camera_vector: {e}")
            # print(f"w2c_mat: {w2c_mat}, has nan: {torch.isnan(w2c_mat).any()}")
            print(f"CusolverError in inv_K of Depth2Normal")
            inv_K = torch.linalg.inv(intrinsics.cpu()).to(depth.device)

        xyz = self.back_projection(depth, inv_K, xy, scale=scale) # [N, 4, HxW]

        xyz = xyz.view(depth.shape[0], 3, H, W)
        xyz = xyz[:,:3].permute(0, 2, 3, 1).contiguous() # [b, h, w, c]

        mask = masks.squeeze(1)
        if B <= 8:
            return robust_normal_from_xyz(xyz, mask)

        # Four cross products per pixel otherwise stay live for every frame.
        from torch.utils.checkpoint import checkpoint
        chunks = [checkpoint(robust_normal_from_xyz, points, valid, use_reentrant=False)
                  for points, valid in zip(xyz.split(8), mask.split(8), strict=True)]
        return tuple(torch.cat(parts) for parts in zip(*chunks))
