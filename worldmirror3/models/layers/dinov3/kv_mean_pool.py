"""Lightweight K/V spatial mean-pool adapter for DINOv3 self-attention."""
from typing import Optional, Tuple, Union
import torch
import torch.nn as nn
from torch import Tensor
from ..interpolate import safe_interpolate2d


def _normalize_kernel(kernel: Union[int, Tuple[int, int]]) -> Tuple[int, int]:
    """Coerce ``kernel`` into a ``(kh, kw)`` tuple of positive ints."""
    if isinstance(kernel, int):
        kh = kw = int(kernel)
    else:
        kh, kw = (int(kernel[0]), int(kernel[1]))
    assert kh >= 1 and kw >= 1, f'kv_mean_pool kernel must be >= 1, got ({kh}, {kw})'
    return (kh, kw)


def _make_mean_pool_conv(channels: int, kernel: Tuple[int, int]) -> nn.Conv2d:
    """Depthwise 2-D conv initialised as a uniform mean-pool kernel."""
    kh, kw = kernel
    conv = nn.Conv2d(channels, channels, kernel_size=(kh, kw),
                     stride=(kh, kw), padding=0, bias=False, groups=channels)
    with torch.no_grad():
        conv.weight.fill_(1.0 / float(kh * kw))
    return conv


class DinoV3KVMeanPool(nn.Module):
    """Spatial K/V mean-pool adapter shared by K and V branches."""

    def __init__(self, num_heads: int, head_dim: int, kernel_k: Union[int, Tuple[int, int]] = (2, 2), kernel_v: Union[int, Tuple[int, int]] = (2, 2), compress_norm: bool = True, eps: float = 1e-06) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.kernel_k = _normalize_kernel(kernel_k)
        self.kernel_v = _normalize_kernel(kernel_v)
        self.k_enabled = self.kernel_k[0] > 1 or self.kernel_k[1] > 1
        self.v_enabled = self.kernel_v[0] > 1 or self.kernel_v[1] > 1
        channels = self.num_heads * self.head_dim
        self.k_conv = _make_mean_pool_conv(channels, self.kernel_k) if self.k_enabled else None
        self.v_conv = _make_mean_pool_conv(channels, self.kernel_v) if self.v_enabled else None
        if compress_norm and self.k_enabled:
            self.k_norm = nn.LayerNorm(self.head_dim, eps=eps)
        else:
            self.k_norm = None
        if compress_norm and self.v_enabled:
            self.v_norm = nn.LayerNorm(self.head_dim, eps=eps)
        else:
            self.v_norm = None

    @property
    def enabled(self) -> bool:
        """True iff at least one of K / V branches actually compresses."""
        return self.k_enabled or self.v_enabled

    def _compress_branch(self, kv_image: Tensor, conv: Optional[nn.Conv2d], norm: Optional[nn.LayerNorm], kernel: Tuple[int, int]) -> Tensor:
        """Compress a single branch (K or V) on its image-token sub-tensor."""
        if conv is None:
            return kv_image
        B, S, ph, pw, H, Hd = kv_image.shape
        kh, kw = kernel
        kv_dtype = kv_image.dtype
        x = kv_image.permute(0, 1, 4, 5, 2, 3).contiguous().reshape(B * S, H * Hd, ph, pw)
        if ph % kh != 0 or pw % kw != 0:
            ph_aligned = (ph + kh - 1) // kh * kh
            pw_aligned = (pw + kw - 1) // kw * kw
            x = safe_interpolate2d(x, size=(ph_aligned, pw_aligned),
                                   mode='bilinear', align_corners=True)
        x = conv(x)
        ph2, pw2 = (int(x.shape[-2]), int(x.shape[-1]))
        out = x.reshape(B, S, H, Hd, ph2, pw2).permute(0, 1, 4, 5, 2, 3).contiguous()
        if norm is not None:
            out = norm(out).to(out.dtype)
        return out.to(kv_dtype)

    def forward(self, k: Tensor, v: Tensor, *, num_special_tokens: int, patch_height: int, patch_width: int) -> Tuple[Tensor, Tensor]:
        """Spatially pool the image tokens of each frame in K and V; special tokens are kept."""
        if not self.enabled:
            return (k, v)
        B, H, T, Hd = k.shape
        assert v.shape == k.shape, f'DinoV3KVMeanPool expects matching K/V shapes, got K={tuple(k.shape)} V={tuple(v.shape)}'
        assert H == self.num_heads and Hd == self.head_dim, f'DinoV3KVMeanPool expects H={self.num_heads}, Hd={self.head_dim}, got H={H}, Hd={Hd}'
        ph, pw = (int(patch_height), int(patch_width))
        num_special = int(num_special_tokens)
        P = num_special + ph * pw
        assert T % P == 0, f'DinoV3KVMeanPool: T={T} not divisible by per-frame token count P={P} (num_special={num_special}, ph*pw={ph * pw})'
        S = T // P

        def _split_special_image(kv: Tensor) -> Tuple[Tensor, Tensor]:
            kv = kv.transpose(1, 2).contiguous()
            kv = kv.reshape(B, S, P, H, Hd)
            special, image = kv.split([num_special, ph * pw], dim=2)
            image = image.reshape(B, S, ph, pw, H, Hd)
            return (special, image)
        k_special, k_image = _split_special_image(k)
        v_special, v_image = _split_special_image(v)
        k_image_c = self._compress_branch(k_image, self.k_conv, self.k_norm, self.kernel_k)
        v_image_c = self._compress_branch(v_image, self.v_conv, self.v_norm, self.kernel_v)
        ph2_k, pw2_k = (int(k_image_c.shape[2]), int(k_image_c.shape[3]))
        ph2_v, pw2_v = (int(v_image_c.shape[2]), int(v_image_c.shape[3]))
        k_image_c_flat = k_image_c.reshape(B, S, ph2_k * pw2_k, H, Hd)
        v_image_c_flat = v_image_c.reshape(B, S, ph2_v * pw2_v, H, Hd)
        k_full = torch.cat([k_special, k_image_c_flat], dim=2).reshape(
            B, S * (num_special + ph2_k * pw2_k), H, Hd)
        v_full = torch.cat([v_special, v_image_c_flat], dim=2).reshape(
            B, S * (num_special + ph2_v * pw2_v), H, Hd)
        k_full = k_full.transpose(1, 2).contiguous()
        v_full = v_full.transpose(1, 2).contiguous()
        return (k_full, v_full)


__all__ = ['DinoV3KVMeanPool']
