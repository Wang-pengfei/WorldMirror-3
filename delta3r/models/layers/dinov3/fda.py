from __future__ import annotations
import math
from typing import Optional, Tuple
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from wm_common.acceleration import current
from .fda_triton import fda


def fda_gate(
    g: Tensor,
    A_log: Tensor,
    dt_bias: Optional[Tensor] = None,
    output_dtype: torch.dtype = torch.float32,
    safe_gate: bool = True,
    lower_bound: float = -5.0,
) -> Tensor:
    H, K = g.shape[-2:]
    g = g.float()
    if dt_bias is not None:
        g = g + dt_bias.view(H, K)
    A = A_log.view(H, 1).float().exp()
    if safe_gate:
        if not -5.0 <= float(lower_bound) < 0.0:
            raise ValueError(
                f"safe_gate=True requires lower_bound in [-5, 0), got {lower_bound!r}."
            )
        g = float(lower_bound) * torch.sigmoid(A * g)
    else:
        g = -A * F.softplus(g)
    return g.to(output_dtype)


class FrameShortConv(nn.Module):
    def __init__(
        self, dim: int, kernel_size: int = 4, bias: bool = False, init: str = "default"
    ):
        super().__init__()
        self.dim = dim
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(
            dim, dim, kernel_size=kernel_size, groups=dim, bias=bias, padding=0
        )
        init = str(init)
        if init not in ("default", "identity"):
            raise ValueError(
                f"FrameShortConv init must be 'default' or 'identity', got {init!r}."
            )
        if init == "identity":
            nn.init.zeros_(self.conv.weight)
            self.conv.weight.data[:, 0, -1] = 1.0
            if self.conv.bias is not None:
                nn.init.zeros_(self.conv.bias)

    def forward(
        self, x: Tensor, *, cache: Optional[Tensor] = None, return_cache: bool = False
    ):
        pad = self.kernel_size - 1
        if cache is None and (not return_cache):
            z = x.transpose(1, 2)
            z = F.pad(z, (pad, 0))
            z = self.conv(z)
            z = z.transpose(1, 2)
            return F.silu(z)
        batch, _t, dim = x.shape
        if dim != self.dim:
            raise ValueError(f"FrameShortConv expected last dim {self.dim}, got {dim}")
        if pad == 0:
            y = F.silu(self.conv(x.transpose(1, 2)).transpose(1, 2))
            if return_cache:
                return (y, x.new_zeros(batch, 0, dim))
            return y
        if cache is None:
            left = x.new_zeros(batch, pad, dim)
        else:
            if cache.shape != (batch, pad, dim):
                raise ValueError(
                    f"short-conv cache shape {tuple(cache.shape)} != expected {(batch, pad, dim)}"
                )
            left = cache
        context = torch.cat([left, x], dim=1)
        y = F.silu(self.conv(context.transpose(1, 2)).transpose(1, 2))
        if return_cache:
            return (y, context[:, -pad:, :].contiguous())
        return y


class GatedRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-05, elementwise_affine: bool = True):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if elementwise_affine else None

    def forward(self, x: Tensor, g: Tensor) -> Tensor:
        dt = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        if self.weight is not None:
            x = x * self.weight.float()
        x = x * torch.sigmoid(g.float())
        return x.to(dt)


class FDA(nn.Module):
    def __init__(
        self,
        hidden_size: int = 2048,
        expand_v: float = 1.0,
        head_dim: int = 128,
        num_heads: int = 16,
        tokens_per_frame: int = 8,
        frames_per_group: int = 4,
        use_short_conv: bool = True,
        conv_size: int = 4,
        conv_bias: bool = False,
        short_conv_init: str = "default",
        allow_neg_eigval: bool = False,
        f_low_rank: Optional[int] = None,
        norm_eps: float = 1e-05,
        safe_gate: bool = True,
        gate_lower_bound: float = -5.0,
        dot_precision: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_k_dim = head_dim
        self.head_v_dim = int(head_dim * expand_v)
        self.key_dim = num_heads * self.head_k_dim
        self.value_dim = num_heads * self.head_v_dim
        self.tokens_per_frame = int(tokens_per_frame)
        self.frames_per_group = int(frames_per_group)
        if dot_precision not in (None, "ieee", "tf32", "tf32x3"):
            raise ValueError(f"Invalid FDA dot_precision: {dot_precision!r}")
        self.dot_precision = dot_precision
        self.use_short_conv = use_short_conv
        self.conv_size = conv_size
        self.short_conv_init = str(short_conv_init)
        self.allow_neg_eigval = allow_neg_eigval
        self.safe_gate = bool(safe_gate)
        self.gate_lower_bound = float(gate_lower_bound)
        if not math.isclose(head_dim * expand_v, self.head_v_dim, rel_tol=1e-05):
            raise ValueError(
                f"expand_v={expand_v} * head_dim={head_dim} is not an integer value ({head_dim * expand_v})."
            )
        self.q_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
        if use_short_conv:
            self.q_conv1d = FrameShortConv(
                self.key_dim, conv_size, conv_bias, init=self.short_conv_init
            )
            self.k_conv1d = FrameShortConv(
                self.key_dim, conv_size, conv_bias, init=self.short_conv_init
            )
            self.v_conv1d = FrameShortConv(
                self.value_dim, conv_size, conv_bias, init=self.short_conv_init
            )
        self.gate_dim = num_heads * self.head_k_dim
        low_rank = f_low_rank if f_low_rank is not None else self.head_v_dim
        self.f_proj = nn.Sequential(
            nn.Linear(hidden_size, low_rank, bias=False),
            nn.Linear(low_rank, self.gate_dim, bias=False),
        )
        self.b_proj = nn.Linear(hidden_size, num_heads, bias=False)
        self.A_log = nn.Parameter(
            torch.log(torch.empty(num_heads, dtype=torch.float32).uniform_(1, 16))
        )
        dt = torch.exp(
            torch.rand(self.gate_dim, dtype=torch.float32)
            * (math.log(0.1) - math.log(0.001))
            + math.log(0.001)
        ).clamp(min=0.0001)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)
        self.g_proj = nn.Sequential(
            nn.Linear(hidden_size, self.head_v_dim, bias=False),
            nn.Linear(self.head_v_dim, self.value_dim, bias=True),
        )
        self.o_norm = GatedRMSNorm(self.head_v_dim, eps=norm_eps)
        self.o_proj = nn.Linear(self.value_dim, hidden_size, bias=False)

    def forward(
        self,
        hidden_states: Tensor,
        *,
        tokens_per_frame: Optional[int] = None,
        frames_per_group: Optional[int] = None,
        initial_state: Optional[Tensor] = None,
        output_final_state: bool = False,
    ) -> Tuple[Tensor, Optional[Tensor], Tensor]:
        B, T, _ = hidden_states.shape
        C = int(tokens_per_frame or self.tokens_per_frame)
        G = int(frames_per_group or self.frames_per_group)
        H, Kd, Vd = (self.num_heads, self.head_k_dim, self.head_v_dim)
        assert T % C == 0, f"T={T} not divisible by tokens_per_frame C={C}"
        Fn = T // C
        if self.use_short_conv:
            q = self.q_conv1d(self.q_proj(hidden_states))
            k = self.k_conv1d(self.k_proj(hidden_states))
            v = self.v_conv1d(self.v_proj(hidden_states))
        else:
            q = F.silu(self.q_proj(hidden_states))
            k = F.silu(self.k_proj(hidden_states))
            v = F.silu(self.v_proj(hidden_states))
        q = q.view(B, T, H, Kd)
        k = k.view(B, T, H, Kd)
        v = v.view(B, T, H, Vd)
        g_raw = self.f_proj(hidden_states).view(B, Fn, C, H, Kd).mean(dim=2)
        g_frame = fda_gate(
            g_raw,
            self.A_log,
            self.dt_bias,
            output_dtype=q.dtype,
            safe_gate=self.safe_gate,
            lower_bound=self.gate_lower_bound,
        )
        b_raw = torch.sigmoid(self.b_proj(hidden_states).float())
        if self.allow_neg_eigval:
            b_raw = b_raw * 2.0
        b_raw = b_raw.view(B, Fn, C, H)
        beta = b_raw.reshape(B, T, H).to(q.dtype)
        o, S = fda(
            q,
            k,
            v,
            beta,
            chunk_seq_length=C,
            frames_per_group=G,
            scale=Kd ** (-0.5),
            g_frame=g_frame,
            initial_state=initial_state,
            output_final_state=output_final_state,
            qk_l2norm=True,
            dot_precision=self.dot_precision,
            use_torch=current(q.device, "delta3r").backend != "native",
        )
        gate = self.g_proj(hidden_states).view(B, T, H, Vd)
        o = self.o_norm(o, gate)
        o = o.reshape(B, T, H * Vd)
        o = self.o_proj(o)
        cg = g_frame[:, -1]
        return (o, S if output_final_state else None, cg)

    def forward_streaming(
        self,
        hidden_states: Tensor,
        *,
        tokens_per_frame: Optional[int] = None,
        frames_per_group: Optional[int] = None,
        past_frame_idx: int = 0,
        conv_state: Optional[
            Tuple[Optional[Tensor], Optional[Tensor], Optional[Tensor]]
        ] = None,
        group_carry_state: Optional[Tensor] = None,
        prefix_buffer: Optional[list] = None,
        detach_state: bool = True,
    ):
        B, C, _ = hidden_states.shape
        G = int(frames_per_group or self.frames_per_group)
        H, Kd, Vd = (self.num_heads, self.head_k_dim, self.head_v_dim)
        p = past_frame_idx % G
        W = self.conv_size
        if prefix_buffer is None:
            prefix_buffer = []
        if conv_state is None:
            conv_state = (None, None, None)
        q_state, k_state, v_state = conv_state

        def _conv_stateful(proj, conv_mod, state):
            z = proj(hidden_states).transpose(1, 2)
            if state is not None:
                z_full = torch.cat([state.to(z.dtype), z], dim=-1)
            else:
                z_full = F.pad(z, (W - 1, 0))
            out = F.conv1d(
                z_full,
                conv_mod.conv.weight,
                bias=conv_mod.conv.bias,
                groups=conv_mod.conv.weight.shape[0],
            )
            out = F.silu(out).transpose(1, 2)
            new_state = z[:, :, -(W - 1) :]
            if detach_state:
                new_state = new_state.detach()
            new_state = new_state.to(z.dtype)
            return (out, new_state)

        if self.use_short_conv:
            q, q_state_new = _conv_stateful(self.q_proj, self.q_conv1d, q_state)
            k, k_state_new = _conv_stateful(self.k_proj, self.k_conv1d, k_state)
            v, v_state_new = _conv_stateful(self.v_proj, self.v_conv1d, v_state)
        else:
            q = F.silu(self.q_proj(hidden_states))
            k = F.silu(self.k_proj(hidden_states))
            v = F.silu(self.v_proj(hidden_states))
            q_state_new = k_state_new = v_state_new = None
        q = q.view(B, C, H, Kd)
        k = k.view(B, C, H, Kd)
        v = v.view(B, C, H, Vd)
        g_raw = self.f_proj(hidden_states).view(B, 1, C, H, Kd).mean(dim=2)
        g_frame_cur = fda_gate(
            g_raw,
            self.A_log,
            self.dt_bias,
            output_dtype=q.dtype,
            safe_gate=self.safe_gate,
            lower_bound=self.gate_lower_bound,
        )
        b_raw = torch.sigmoid(self.b_proj(hidden_states).float())
        if self.allow_neg_eigval:
            b_raw = b_raw * 2.0
        b_raw = b_raw.view(B, 1, C, H)
        beta_cur = b_raw.reshape(B, C, H).to(q.dtype)
        if len(prefix_buffer) != p:
            raise ValueError("FDA group position does not match the streaming state")
        finish = p == G - 1
        if torch.is_grad_enabled():
            # Autograd needs the whole prefix for the analytic group backward.
            prefix = prefix_buffer + [(q, k, v, beta_cur, g_frame_cur)]
            q_g, k_g, v_g, beta_g, g_g = (torch.cat(xs, dim=1) for xs in zip(*prefix))
            o, state = fda(
                q_g,
                k_g,
                v_g,
                beta_g,
                chunk_seq_length=C,
                frames_per_group=G,
                g_frame=g_g,
                initial_state=group_carry_state,
                output_final_state=True,
                qk_l2norm=True,
                dot_precision=self.dot_precision,
                use_torch=current(q.device, "delta3r").backend != "native",
            )
            o_cur = o[:, -C:]
            if not finish:
                state = group_carry_state
                if detach_state:
                    prefix[-1] = tuple(t.detach() for t in prefix[-1])
        else:
            # Keep only the tiny decay prefix. Repeated BF16 additions would
            # round differently from the original grouped cumsum.
            prefix = prefix_buffer + [g_frame_cur]
            log_decay = g_frame_cur
            if p:
                log_decay = torch.cat(prefix, dim=1).cumsum(dim=1)[:, -1:]
            o_cur, state = fda(
                q,
                k,
                v,
                beta_cur,
                chunk_seq_length=C,
                frames_per_group=1,
                g_frame=log_decay,
                initial_state=group_carry_state,
                output_final_state=True,
                finish_group=finish,
                qk_l2norm=True,
                dot_precision=self.dot_precision,
                use_torch=current(q.device, "delta3r").backend != "native",
            )
        gate = self.g_proj(hidden_states).view(B, C, H, Vd)
        o_cur = self.o_norm(o_cur, gate)
        o_cur = o_cur.reshape(B, C, H * Vd)
        o_cur = self.o_proj(o_cur)
        new_conv_state = (q_state_new, k_state_new, v_state_new)
        if detach_state and state is not None:
            state = state.detach()
        return o_cur, new_conv_state, state, [] if finish else prefix
