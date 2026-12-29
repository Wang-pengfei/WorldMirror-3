"""Chunked spatial interpolation for inference."""
import torch
import torch.nn.functional as F


def safe_interpolate2d(x: torch.Tensor, size, mode: str = 'bilinear', align_corners: bool = True) -> torch.Tensor:
    """4-D ``F.interpolate`` that splits the batch when the output exceeds the int32 index limit."""
    INT_MAX = 1610612736
    h_out, w_out = (int(size[0]), int(size[1]))
    n, c = (int(x.shape[0]), int(x.shape[1]))
    out_elements = n * c * h_out * w_out
    if out_elements <= INT_MAX:
        return F.interpolate(x, size=(h_out, w_out), mode=mode, align_corners=align_corners)
    per_sample = c * h_out * w_out
    chunk_size = max(1, INT_MAX // max(per_sample, 1))
    out = x.new_empty((n, c, h_out, w_out))
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        out[start:end] = F.interpolate(x[start:end], size=(
            h_out, w_out), mode=mode, align_corners=align_corners)
    return out
