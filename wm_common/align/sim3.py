"""Sim(3) algebra + weighted Umeyama solver."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Sequence
import torch
__all__ = ['Sim3', 'so3_exp', 'so3_log', 'se3_exp', 'umeyama_sim3', 'sim3_from_shared_frame', 'chain_sim3']


def so3_exp(omega: torch.Tensor) -> torch.Tensor:
    """Rodrigues formula, batched and numerically safe near ``|omega| -> 0``."""
    if omega.shape[-1] != 3:
        raise ValueError(f'omega must be (..., 3), got {tuple(omega.shape)}')
    theta = omega.norm(dim=-1, keepdim=True)
    small = theta < 1e-08
    zero = torch.zeros_like(omega[..., 0])
    wx, wy, wz = (omega[..., 0], omega[..., 1], omega[..., 2])
    K = torch.stack([torch.stack([zero, -wz, wy], dim=-1), torch.stack([wz, zero, -wx],
                    dim=-1), torch.stack([-wy, wx, zero], dim=-1)], dim=-2)
    theta_safe = torch.where(small, torch.ones_like(theta), theta)
    t2 = (theta_safe ** 2).unsqueeze(-1)
    t1 = theta_safe.unsqueeze(-1)
    a = torch.sin(t1) / t1
    b = (1.0 - torch.cos(t1)) / t2
    small_ = small.unsqueeze(-1)
    a = torch.where(small_, torch.ones_like(a), a)
    b = torch.where(small_, torch.full_like(b, 0.5), b)
    eye = torch.eye(3, dtype=omega.dtype, device=omega.device).expand_as(K)
    return eye + a * K + b * (K @ K)


def so3_log(R: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`so3_exp` (batched, ``(..., 3, 3) -> (..., 3)``)."""
    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos_theta = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0)
    theta = torch.acos(cos_theta)
    vee = torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] -
                      R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], dim=-1)
    small = theta < 1e-06
    denom = torch.where(small, torch.ones_like(theta), 2.0 * torch.sin(theta))
    scale = torch.where(small, torch.full_like(theta, 0.5), theta / denom)
    return scale.unsqueeze(-1) * vee


def se3_exp(xi: torch.Tensor) -> torch.Tensor:
    """Cheap SE(3) retraction: ``xi = [omega, rho] -> [[exp(omega), rho],[0,1]]``."""
    if xi.shape[-1] != 6:
        raise ValueError(f'xi must be (..., 6), got {tuple(xi.shape)}')
    R = so3_exp(xi[..., :3])
    rho = xi[..., 3:]
    out = torch.zeros(*xi.shape[:-1], 4, 4, dtype=xi.dtype, device=xi.device)
    out[..., :3, :3] = R
    out[..., :3, 3] = rho
    out[..., 3, 3] = 1.0
    return out


@dataclass
class Sim3:
    """A similarity transform ``y = s * (R @ x) + t``."""
    scale: torch.Tensor
    rot: torch.Tensor
    trans: torch.Tensor

    def __post_init__(self) -> None:
        self.scale = torch.as_tensor(self.scale)
        if self.scale.ndim != 0:
            self.scale = self.scale.reshape(())
        if tuple(self.rot.shape) != (3, 3):
            raise ValueError(f'rot must be (3, 3), got {tuple(self.rot.shape)}')
        if tuple(self.trans.shape) != (3,):
            raise ValueError(f'trans must be (3,), got {tuple(self.trans.shape)}')

    @staticmethod
    def identity(dtype: torch.dtype = torch.float64, device: Optional[torch.device] = None) -> 'Sim3':
        return Sim3(scale=torch.ones((), dtype=dtype, device=device), rot=torch.eye(3, dtype=dtype, device=device), trans=torch.zeros(3, dtype=dtype, device=device))

    @staticmethod
    def from_parts(scale, rot, trans) -> 'Sim3':
        return Sim3(scale=torch.as_tensor(scale), rot=rot, trans=trans)

    def to(self, *, dtype: Optional[torch.dtype] = None, device: Optional[torch.device] = None) -> 'Sim3':
        kw = {}
        if dtype is not None:
            kw['dtype'] = dtype
        if device is not None:
            kw['device'] = device
        if not kw:
            return self
        return Sim3(self.scale.to(**kw), self.rot.to(**kw), self.trans.to(**kw))

    def to_matrix(self) -> torch.Tensor:
        """``(4, 4)`` matrix with ``s*R`` in the linear block."""
        M = torch.zeros(4, 4, dtype=self.rot.dtype, device=self.rot.device)
        M[:3, :3] = self.scale * self.rot
        M[:3, 3] = self.trans
        M[3, 3] = 1.0
        return M

    def as_vector(self) -> torch.Tensor:
        """``(7,)`` = ``[log_scale, axis_angle(3), trans(3)]`` (for logging)."""
        return torch.cat([self.scale.log().reshape(1), so3_log(self.rot), self.trans], dim=0)

    def inverse(self) -> 'Sim3':
        s_inv = 1.0 / self.scale
        R_inv = self.rot.transpose(-1, -2)
        return Sim3(scale=s_inv, rot=R_inv, trans=-s_inv * (R_inv @ self.trans))

    def compose(self, other: 'Sim3') -> 'Sim3':
        """Return ``self @ other``, i.e. apply ``other`` first."""
        return Sim3(scale=self.scale * other.scale, rot=self.rot @ other.rot, trans=self.scale * (self.rot @ other.trans) + self.trans)

    def __matmul__(self, other: 'Sim3') -> 'Sim3':
        return self.compose(other)

    def apply_points(self, pts: torch.Tensor) -> torch.Tensor:
        """Transform ``(..., 3)`` points."""
        rot = self.rot.to(pts.dtype)
        return self.scale.to(pts.dtype) * (pts @ rot.transpose(-1, -2)) + self.trans.to(pts.dtype)

    def apply_c2w(self, c2w: torch.Tensor) -> torch.Tensor:
        """Transform ``(..., 4, 4)`` camera-to-world poses into the new frame."""
        rot = self.rot.to(c2w.dtype)
        out = c2w.clone()
        out[..., :3, :3] = rot @ c2w[..., :3, :3]
        out[..., :3, 3] = self.apply_points(c2w[..., :3, 3])
        return out

    def apply_depth(self, depth: torch.Tensor) -> torch.Tensor:
        """Metric depth transforms by the scale factor only."""
        return depth * self.scale.to(depth.dtype)


def umeyama_sim3(src: torch.Tensor, dst: torch.Tensor, weights: Optional[torch.Tensor] = None, *, with_scale: bool = True, eps: float = 1e-12) -> Sim3:
    """Closed-form weighted Umeyama: find ``T`` minimising ``sum w |T(src)-dst|^2``."""
    if src.shape != dst.shape or src.ndim != 2 or src.shape[-1] != 3:
        raise ValueError(
            f'src/dst must both be (N, 3); got {tuple(src.shape)} and {tuple(dst.shape)}')
    n = src.shape[0]
    if n < 3:
        raise ValueError(f'need >= 3 correspondences for Sim(3), got {n}')
    src64 = src.detach().to(torch.float64)
    dst64 = dst.detach().to(torch.float64)
    if weights is None:
        w = torch.full((n,), 1.0 / n, dtype=torch.float64, device=src64.device)
    else:
        w = weights.detach().to(torch.float64).reshape(-1).clamp_min(0.0)
        if w.shape[0] != n:
            raise ValueError(f'weights must be (N,) with N={n}, got {tuple(w.shape)}')
        total = w.sum()
        if total <= eps:
            raise ValueError('all correspondence weights are zero')
        w = w / total
    mu_s = (w[:, None] * src64).sum(0)
    mu_d = (w[:, None] * dst64).sum(0)
    Xs = src64 - mu_s
    Xd = dst64 - mu_d
    sigma = (w[:, None] * Xd).transpose(0, 1) @ Xs
    U, S, Vh = torch.linalg.svd(sigma)
    d = torch.ones(3, dtype=torch.float64, device=src64.device)
    if torch.det(U) * torch.det(Vh) < 0:
        d[-1] = -1.0
    R = U @ torch.diag(d) @ Vh
    if with_scale:
        var_s = (w * (Xs ** 2).sum(-1)).sum()
        scale = (S * d).sum() / var_s.clamp_min(eps)
        if not torch.isfinite(scale) or scale <= 0:
            scale = torch.ones((), dtype=torch.float64, device=src64.device)
    else:
        scale = torch.ones((), dtype=torch.float64, device=src64.device)
    t = mu_d - scale * (R @ mu_s)
    return Sim3(scale=scale, rot=R, trans=t)


def sim3_from_shared_frame(src_points: torch.Tensor, dst_points: torch.Tensor, valid: Optional[torch.Tensor] = None, weights: Optional[torch.Tensor] = None, *, max_points: int = 20000, ransac_iters: int = 0, ransac_thresh_ratio: float = 0.05, generator: Optional[torch.Generator] = None) -> Sim3:
    """Sim(3) from the *same pixels* of one shared frame seen by two chunks."""
    src = src_points.reshape(-1, 3)
    dst = dst_points.reshape(-1, 3)
    w = None if weights is None else weights.reshape(-1)
    m = torch.isfinite(src).all(-1) & torch.isfinite(dst).all(-1)
    if valid is not None:
        m = m & valid.reshape(-1).to(torch.bool)
    idx = torch.nonzero(m, as_tuple=False).reshape(-1)
    if idx.numel() < 3:
        raise ValueError(f'shared-frame alignment needs >= 3 valid pixels, got {int(idx.numel())}')
    if idx.numel() > max_points:
        gen = generator if generator is None or generator.device.type == idx.device.type else None
        pick = torch.randperm(idx.numel(), generator=gen, device=idx.device)[:max_points]
        idx = idx[pick]
    src, dst = (src[idx], dst[idx])
    w = None if w is None else w[idx]
    if ransac_iters <= 0 or src.shape[0] < 8:
        return umeyama_sim3(src, dst, w)
    scale_ref = (dst - dst.mean(0)).norm(dim=-1).median().clamp_min(1e-08)
    thresh = float(scale_ref) * ransac_thresh_ratio
    best_inliers: Optional[torch.Tensor] = None
    best_count = -1
    n = src.shape[0]
    gen = generator if generator is None or generator.device.type == src.device.type else None
    for _ in range(int(ransac_iters)):
        sel = torch.randperm(n, generator=gen, device=src.device)[:3]
        try:
            cand = umeyama_sim3(src[sel], dst[sel], None)
        except ValueError:
            continue
        err = (cand.apply_points(src.to(torch.float64)) - dst.to(torch.float64)).norm(dim=-1)
        inl = err < thresh
        cnt = int(inl.sum())
        if cnt > best_count:
            best_count, best_inliers = (cnt, inl)
    if best_inliers is None or best_count < 3:
        return umeyama_sim3(src, dst, w)
    return umeyama_sim3(src[best_inliers], dst[best_inliers], None if w is None else w[best_inliers])


def chain_sim3(relatives: Sequence[Sim3]) -> list:
    """Accumulate relative transforms into absolute ones."""
    if not relatives:
        return [Sim3.identity()]
    dtype = relatives[0].rot.dtype
    device = relatives[0].rot.device
    out = [Sim3.identity(dtype=dtype, device=device)]
    for rel in relatives:
        out.append(out[-1].compose(rel))
    return out
