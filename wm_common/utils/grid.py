import torch


def position_grid_to_embed(pos_grid: torch.Tensor, embed_dim: int, omega_0: float = 100) -> torch.Tensor:
    """Convert 2D position grid (HxWx2) to sinusoidal embeddings (HxWxC)."""
    H, W, grid_dim = pos_grid.shape
    assert grid_dim == 2
    assert embed_dim % 2 == 0
    device = pos_grid.device
    pos_flat = pos_grid.reshape(-1, grid_dim)
    omega = torch.arange(embed_dim // 4, dtype=torch.float32 if device.type ==
                         'mps' else torch.double, device=device)
    omega /= embed_dim / 4.0
    omega = 1.0 / omega_0 ** omega
    pos_x = pos_flat[:, 0].reshape(-1)
    pos_y = pos_flat[:, 1].reshape(-1)
    out_x = torch.einsum('m,d->md', pos_x, omega)
    out_y = torch.einsum('m,d->md', pos_y, omega)
    emb_x = torch.cat([torch.sin(out_x), torch.cos(out_x)], dim=1)
    emb_y = torch.cat([torch.sin(out_y), torch.cos(out_y)], dim=1)
    emb = torch.cat([emb_x, emb_y], dim=-1)
    return emb.float().view(H, W, embed_dim)


def create_uv_grid(width: int, height: int, aspect_ratio: float = None, dtype: torch.dtype = None, device: torch.device = None) -> torch.Tensor:
    """Create a normalized UV grid of shape (width, height, 2)."""
    if aspect_ratio is None:
        aspect_ratio = float(width) / float(height)
    diag_factor = (aspect_ratio ** 2 + 1.0) ** 0.5
    span_x = aspect_ratio / diag_factor
    span_y = 1.0 / diag_factor
    left_x = -span_x * (width - 1) / width
    right_x = span_x * (width - 1) / width
    top_y = -span_y * (height - 1) / height
    bottom_y = span_y * (height - 1) / height
    x_coords = torch.linspace(left_x, right_x, steps=width, dtype=dtype, device=device)
    y_coords = torch.linspace(top_y, bottom_y, steps=height, dtype=dtype, device=device)
    uu, vv = torch.meshgrid(x_coords, y_coords, indexing='xy')
    uv_grid = torch.stack((uu, vv), dim=-1)
    return uv_grid
