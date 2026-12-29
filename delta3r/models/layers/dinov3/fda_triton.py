"""Triton implementation of decay-aware frame-wise causal FDA (forward+backward).

Design:
  * A "chunk" is a single FRAME of ``C`` tokens laid out frame-major
    (row index = f*C + c). This is exactly the natural ``T = F*C`` token order.
  * Per-frame decay is folded via the cumulative-decay normalization
    (``Kq = K (.) P``, ``Kk = K (.) P^-1``, ``Qq = Q (.) P``).
  * KEY SIMPLIFICATION: with frame-major layout the coupling matrix N is *block
    strictly-lower over frames* (frame-diagonal = 0), so forward substitution
    over frames collapses to a plain linear recurrence on a running ``K x V``
    state -- no triangular solve, no dense ``[CG,CG]`` tile. Within each frame
    the delta update is independent per token, so the C tokens are tiled into
    ``BT<=64`` blocks.

The Triton FORWARD (``FDA_FWD``, default "split"):
  * "split": FA serial state scan (carries the running state, stores per-frame
    S_out + optional S_in) -> FB per-frame parallel output projection
    ``O = Qq @ S_out`` on grid (N*H, F). Peels the output off the serial path
    for high occupancy at large F / feature dim.
  * "fused": a single streaming kernel doing both passes per frame.
The Triton BACKWARD (``FDA_BWD``, default "split"): the analytic reverse
  scan -- D1 serial dS carry (stores per-frame dS_plus) -> D2 per-frame parallel
  input grads on grid (N*H, F); "fused" is the single-kernel equivalent.

Entry points:
  * ``fda_recurrent`` -- pure-torch frame recurrence; exact twin that
    forms no [CG,CG] tile (scales to large C*G; the reference the Triton kernels
    and the analytic backward are validated against).
  * ``fda_triton``    -- Triton forward (GPU only).
  * ``fda``           -- differentiable entry (pads F to a multiple
    of G with trailing no-op frames; Triton forward with optional analytic backward).

Layout (no GVA -> HV == H):
  q, k : (N, T, H, K)     T = F * C
  v    : (N, T, H, V)
  beta : (N, T, H)        per-token write strength. May vary per token WITHIN a
                          frame -- the effective ``beta_f * lambda_c`` of the
                          weighted per-token loss (per-token importance lambda_c).
                          ``lambda_c == 1`` (all C tokens of a frame equal) is the
                          original frame-constant special case. The torch
                          references, the Triton FORWARD and the analytic Triton
                          BACKWARD all honor per-token beta: d beta is emitted PER
                          TOKEN (dL/dbeta_c = sum_V dR_c (.) resid_c), so with the
                          lambda fold (beta_eff = beta_f * lambda_c) autograd
                          recovers d beta_f and d lambda_c exactly. ``lambda_c == 1``
                          makes the per-frame sum equal the old frame-constant d beta.
  g_frame : (N, F, H, K)  per-frame log-decay (<= 0); None -> no decay
  state S : (N, H, K, V)
"""
from __future__ import annotations

import os

import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except (ImportError, OSError):  # optional Triton
    triton = None
    tl = None
    _HAS_TRITON = False


def _is_pow2(x):
    return x > 0 and (x & (x - 1)) == 0


# --------------------------------------------------------------------------- #
# Global dot-precision switch for the Triton kernels                            #
# --------------------------------------------------------------------------- #
# Every ``tl.dot`` in the FDA kernels reads its ``input_precision`` from
# the ``DOT_PREC`` constexpr, resolved from this global at launch time:
#   * "ieee"   : true fp32 accumulation. DEFAULT. Required to match
#                ``fda_naive`` element-wise -- the v1 finite-Neumann
#                series grows O(1e2-1e3) intermediates that then cancel back to
#                O(1), so tf32's ~1e-3 relative error would leave O(1) absolute
#                error. Keep this for the x=y parity / consistency checks.
#   * "tf32"   : Ampere+ tf32 tensor cores -- 3-8x faster fp32 matmul, but only
#                ~1e-3 relative accuracy. Fine for the v2 recurrent kernel (no
#                amplification); NOT faithful to the fp32 reference for v1.
#   * "tf32x3" : 3-pass tf32 (~fp32 accuracy at ~2x tf32 cost).
# Because DOT_PREC is a constexpr kernel arg, switching it triggers a correct
# Triton recompile (the global only feeds the launch-time value).
_DEFAULT_DOT_PRECISION = "ieee"

# One-shot notice when FDA_BWD=fused is downgraded for determinism.
_WARNED_FDA_FUSED_DETERMINISTIC = False


# --------------------------------------------------------------------------- #
# Helper: per-group cumulative log-decay (P_f = exp(cumsum_{j<=f} g), reset/grp) #
# --------------------------------------------------------------------------- #
def _group_cumlogdecay(g_frame, F, G):
    """g_frame (N,F,H,K) -> logP (N,F,H,K), cumulative over frames WITHIN groups."""
    N, _, H, K = g_frame.shape
    n_groups = F // G
    gg = g_frame.view(N, n_groups, G, H, K)
    logP = torch.cumsum(gg, dim=2)                      # (N,ng,G,H,K)  [j<=f]
    return logP.reshape(N, F, H, K)

# --------------------------------------------------------------------------- #
# Frame-recurrent torch reference (memory-light twin; scales to large C*G)      #
# --------------------------------------------------------------------------- #
def fda_recurrent(
    q, k, v, beta, *, chunk_seq_length, frames_per_group, scale=None,
    g_frame=None, initial_state=None, output_final_state=False,
    qk_l2norm=False, l2norm_eps=1e-6, finish_group=True,
):
    """Frame-recurrent FDA forward -- exact twin of ``fda_naive``.

    The coupling matrix ``N = M_strict (.) beta (.) (Kq Kk^T) / C`` is block
    strictly-lower OVER FRAMES, so its frame-diagonal is zero: tokens within a
    frame never delta-couple to each other. Forward substitution over frames
    therefore collapses to a plain linear recurrence on a running ``K x V``
    state ``S~`` (no dense ``[CG,CG]`` tile is ever formed):

        R_f      = beta_f (.) (V_f - Kq_f @ S~)          # C x V
        S~       = S~ + (Kk_f^T @ R_f) / C               # K x V   (accumulate)
        O_f      = Qq_f @ S~                             # C x V   (state incl. f)
        S_out    = P_last (.) S~   (at each group end; S~ resets to group input)

    One can prove (see module notes) that ``R_f``, ``O_f`` and ``S_out`` equal
    ``fda_naive`` element-wise, because
    ``R_f = rhs_f - sum_{f'<f} N_{f,f'} R_{f'}`` and
    ``O[i in f] = Qq[i] @ (S_in + (1/C) sum_{f'<=f} Kk_{f'}^T R_{f'}) = Qq[i] @ S~``.
    Unlike the naive/Neumann twin it never allocates a ``[CG,CG]`` matrix, so it
    supports arbitrarily large ``C * frames_per_group`` and is the reference the
    sub-chunked Triton kernel (``fda_triton`` v2) is validated
    against. It is also fully autograd-differentiable (used as the large-``C*G``
    backward reference).
    """
    if qk_l2norm:
        import torch.nn.functional as _F
        q = _F.normalize(q, dim=-1, eps=l2norm_eps)
        k = _F.normalize(k, dim=-1, eps=l2norm_eps)
    N, T, H, K = q.shape
    Vd = v.shape[-1]
    C = int(chunk_seq_length)
    G = int(frames_per_group)
    assert T % C == 0
    F = T // C
    assert F % G == 0
    n_groups = F // G
    if scale is None:
        scale = K ** -0.5

    qf = (q * scale).view(N, F, C, H, K)
    kf = k.view(N, F, C, H, K)
    vf = v.view(N, F, C, H, Vd)
    # Per-token write strength (NO frame-constant collapse): each token c in a
    # frame keeps its own effective beta_f * lambda_c; lambda_c == 1 degenerates
    # to the original frame-constant behavior element-wise.
    beta_t = beta.view(N, F, C, H)                        # (N,F,C,H) per-token
    use_decay = g_frame is not None
    if use_decay:
        logP = _group_cumlogdecay(g_frame, F, G).to(q.dtype)          # (N,F,H,K)

    S = q.new_zeros(N, H, K, Vd)
    if initial_state is not None:
        S = S + initial_state
    outs = []
    for gi in range(n_groups):
        for f in range(G):
            fr = gi * G + f
            k_f = kf[:, fr].transpose(1, 2)               # (N,H,C,K)
            q_f = qf[:, fr].transpose(1, 2)               # (N,H,C,K)
            v_f = vf[:, fr].transpose(1, 2)               # (N,H,C,V)
            b_f = beta_t[:, fr].transpose(1, 2)[..., None]  # (N,H,C,1) per-token
            if use_decay:
                lp = logP[:, fr]                          # (N,H,K)
                P = lp.exp()[:, :, None, :]               # (N,H,1,K)
                Pinv = (-lp).exp()[:, :, None, :]
                Kq = k_f * P
                Kk = k_f * Pinv
                Qq = q_f * P
            else:
                Kq = Kk = k_f
                Qq = q_f
            R = b_f * (v_f - Kq @ S)                      # (N,H,C,V)
            S = S + (Kk.transpose(-1, -2) @ R) / C        # (N,H,K,V)
            outs.append(Qq @ S)                           # (N,H,C,V) state incl. f
        if use_decay and (finish_group or gi < n_groups - 1):
            P_last = logP[:, gi * G + G - 1].exp()        # (N,H,K)
            S = P_last.unsqueeze(-1) * S
    o = torch.stack(outs, 1)                              # (N,F,H,C,V)
    o = o.permute(0, 1, 3, 2, 4).reshape(N, T, H, Vd)     # frame-major tokens
    return o, (S if output_final_state else None)


# --------------------------------------------------------------------------- #
# Triton forward kernel v2 -- sub-chunked frame recurrence (large C*G support)  #
# --------------------------------------------------------------------------- #
# A "chunk" is a single FRAME (C tokens) and the intra-chunk
# solve is TRIVIAL (frame-diagonal of N is zero -> no UT-transform needed). It
# streams a running K x V state across frames and tiles the C tokens into blocks
# of BT, so no ``[CG,CG]`` tile is ever materialized and C*G is unbounded.
if _HAS_TRITON:

    @triton.jit(do_not_specialize=['N', 'T', 'F', 'C', 'NG', 'NC'])
    def _fda_fwd_kernel_v2(
        q, k, v, beta, logP, o, h0, ht, states,
        scale,
        N, T, H: tl.constexpr, F,
        K: tl.constexpr, V: tl.constexpr, C, G: tl.constexpr,
        NG, BT: tl.constexpr, NC,
        BV: tl.constexpr, NV: tl.constexpr,
        USE_DECAY: tl.constexpr, USE_INIT: tl.constexpr, STORE_FINAL: tl.constexpr,
        FINISH_GROUP: tl.constexpr = True,
        STORE_STATES: tl.constexpr = False, DOT_PREC: tl.constexpr = "ieee",
        USE_QK_L2NORM: tl.constexpr = False, L2_EPS: tl.constexpr = 1e-6,
    ):
        # one program per (batch n, head h, V-block); loops groups -> frames ->
        # C-tiles. The running K x V state factorizes column-wise over V (R, dS
        # and O are all independent per V column), so each V-block owns its own
        # [K, BV] state slice for the whole sequence with no cross-block coupling.
        # This lifts the grid from (N*H,) to (N*H, NV), i.e. NV-fold more programs
        # -- the occupancy fix that matters when C (hence per-program work) is big.
        i_nh = tl.program_id(0)
        i_v = tl.program_id(1)
        i_n = i_nh // H
        i_h = i_nh % H

        o_k = tl.arange(0, K)
        o_v = i_v * BV + tl.arange(0, BV)                # this program's V-block
        o_t = tl.arange(0, BT)

        # persistent running state S~ : (K, BV) in fp32.
        b_S = tl.zeros([K, BV], dtype=tl.float32)
        if USE_INIT:
            p_h0 = h0 + i_nh * K * V + o_k[:, None] * V + o_v[None, :]
            b_S += tl.load(p_h0).to(tl.float32)

        for gi in range(0, NG):
            for f in range(0, G):
                fr = gi * G + f                          # global frame id
                tok0 = fr * C
                if USE_DECAY:
                    p_lp = logP + (i_n * F + fr) * H * K + i_h * K + o_k
                    b_lp = tl.load(p_lp).to(tl.float32)  # (K,) cumulative logP_f
                    b_P = tl.exp(b_lp)
                    b_Pinv = tl.exp(-b_lp)

                # persist this frame's INPUT state S~ (needed by the recurrent
                # analytic backward). Layout: states[N,H,F,K,V], this program owns
                # the [K, BV] V-slice (i_v). fp32.
                if STORE_STATES:
                    p_stf = states + ((i_n * H + i_h) * F + fr) * K * V \
                        + o_k[:, None] * V + o_v[None, :]
                    tl.store(p_stf, b_S.to(states.dtype.element_ty))

                # ---- pass 1: S~ += (sum_c Kk_c^T R_c) / C ; R independent per c
                b_dS = tl.zeros([K, BV], dtype=tl.float32)
                for ci in range(0, NC):
                    offs = ci * BT + o_t
                    m = offs < C
                    base_qk = (i_n * T + tok0) * H * K + i_h * K
                    base_v = (i_n * T + tok0) * H * V + i_h * V
                    base_b = (i_n * T + tok0) * H + i_h
                    p_k = k + base_qk + offs[:, None] * (H * K) + o_k[None, :]
                    p_v = v + base_v + offs[:, None] * (H * V) + o_v[None, :]
                    p_b = beta + base_b + offs * H
                    b_k = tl.load(p_k, mask=m[:, None], other=0.0).to(tl.float32)
                    b_v = tl.load(p_v, mask=m[:, None], other=0.0).to(tl.float32)
                    b_beta = tl.load(p_b, mask=m, other=0.0).to(tl.float32)
                    if USE_QK_L2NORM:
                        b_k, _, _ = _l2norm_fwd_tile(b_k, m, K, L2_EPS)
                    if USE_DECAY:
                        b_Kq = b_k * b_P[None, :]
                        b_Kk = b_k * b_Pinv[None, :]
                    else:
                        b_Kq = b_k
                        b_Kk = b_k
                    # IEEE (true fp32) to match the fp32 torch reference.
                    b_R = b_beta[:, None] * (
                        b_v - tl.dot(b_Kq, b_S, input_precision=DOT_PREC))  # (BT,BV)
                    b_R = tl.where(m[:, None], b_R, 0.0)
                    b_dS += tl.dot(tl.trans(b_Kk), b_R, input_precision=DOT_PREC)
                b_S += b_dS / C

                # ---- pass 2: O_c = Qq_c @ S~  (state now includes frame f)
                for ci in range(0, NC):
                    offs = ci * BT + o_t
                    m = offs < C
                    base_qk = (i_n * T + tok0) * H * K + i_h * K
                    base_v = (i_n * T + tok0) * H * V + i_h * V
                    p_q = q + base_qk + offs[:, None] * (H * K) + o_k[None, :]
                    b_q = tl.load(p_q, mask=m[:, None], other=0.0).to(tl.float32)
                    if USE_QK_L2NORM:
                        b_q, _, _ = _l2norm_fwd_tile(b_q, m, K, L2_EPS)
                    b_q = b_q * scale
                    if USE_DECAY:
                        b_Qq = b_q * b_P[None, :]
                    else:
                        b_Qq = b_q
                    b_O = tl.dot(b_Qq, b_S, input_precision=DOT_PREC)      # (BT,BV)
                    p_o = o + base_v + offs[:, None] * (H * V) + o_v[None, :]
                    tl.store(p_o, b_O.to(o.dtype.element_ty), mask=m[:, None])

            # group boundary: apply the last-frame cumulative decay to the state.
            if USE_DECAY and FINISH_GROUP:
                fr_last = gi * G + (G - 1)
                p_lpl = logP + (i_n * F + fr_last) * H * K + i_h * K + o_k
                b_lpl = tl.load(p_lpl).to(tl.float32)
                b_S = tl.exp(b_lpl)[:, None] * b_S

        if STORE_FINAL:
            p_ht = ht + i_nh * K * V + o_k[:, None] * V + o_v[None, :]
            tl.store(p_ht, b_S.to(ht.dtype.element_ty))


# --------------------------------------------------------------------------- #
# Triton forward v2b -- SPLIT frame-recurrent forward (max parallelism)         #
# --------------------------------------------------------------------------- #
# The single fused v2 forward above is serial over frames on a grid of only
# (N*H, NV) programs, and each frame does BOTH the state update (pass 1) AND the
# output projection (pass 2) inside the serial loop. But the output
#     O_c = Qq_c @ S_out_f            (S_out_f = state INCLUDING frame f)
# is, once S_out_f is known, INDEPENDENT across frames and across the C tokens.
# So -- mirroring the backward split -- we peel the output off the serial path:
#   * kernel FA (serial, lean): reverse... no, FORWARD-scan frames carrying the
#     running state; each frame runs ONLY pass 1 (state update) and STORES the
#     per-frame INPUT state S_in AND the post-frame OUTPUT state S_out. The
#     serial critical path per frame is now ~NC dots (was ~2*NC).
#   * kernel FB (parallel): grid (N*H, F) -- one program per (n,h,FRAME), each
#     owning the FULL V, reads S_out and emits O_c = Qq_c @ S_out for its frame.
#     Frames never overlap -> plain stores, F-fold more programs (F=512 -> 2048).
# S_out_f is the state AFTER frame f's delta update but BEFORE the group-boundary
# decay (which only rescales the carry INTO the next group, not this frame's O).
if _HAS_TRITON:

    @triton.jit
    def _l2norm_fwd_tile(x, m, K: tl.constexpr, EPS: tl.constexpr):
        """Row-wise L2 normalize a [BT,K] tile over the K axis (masked rows->0).

        Returns (xhat, inv, big) where xhat = x * inv, inv = 1/max(||x||,EPS),
        and big = (||x|| > EPS) as float. Matches ``F.normalize(dim=-1, eps=EPS)``.
        ``m`` is the [BT] validity mask.
        """
        n2 = tl.sum(x * x, axis=1)                       # (BT,) squared row norm
        n = tl.sqrt(n2)
        big = (n > EPS).to(tl.float32)
        inv = 1.0 / tl.where(n > EPS, n, EPS)            # 1/max(||x||,EPS)
        xhat = x * inv[:, None]
        xhat = tl.where(m[:, None], xhat, 0.0)
        return xhat, inv, big

    @triton.jit
    def _l2norm_bwd_tile(xhat, inv, big, dxhat, m):
        """VJP of row-wise L2 normalize. Given the normalized tile ``xhat``, the
        forward ``inv``/``big`` from :func:`_l2norm_fwd_tile`, and the upstream
        grad ``dxhat`` (dL/d xhat), return dL/d x (raw), all [BT,K].

        n>EPS: dx = inv*(dxhat - xhat*(dxhat.xhat));  n<=EPS (linear): dx = inv*dxhat.
        Unified via ``big`` (1.0 iff n>EPS) gating the projection term.
        """
        proj = tl.sum(dxhat * xhat, axis=1)              # (BT,)
        dx = inv[:, None] * (dxhat - big[:, None] * xhat * proj[:, None])
        dx = tl.where(m[:, None], dx, 0.0)
        return dx

    @triton.jit(do_not_specialize=['N', 'T', 'F', 'C', 'NG', 'NC'])
    def _fda_fwd_state_kernel(
        q, k, v, beta, logP, h0, ht, s_in, s_out,
        scale,
        N, T, H: tl.constexpr, F,
        K: tl.constexpr, V: tl.constexpr, C, G: tl.constexpr,
        NG, BT: tl.constexpr, NC,
        BV: tl.constexpr, NV: tl.constexpr,
        USE_DECAY: tl.constexpr, USE_INIT: tl.constexpr, STORE_FINAL: tl.constexpr,
        FINISH_GROUP: tl.constexpr = True,
        STORE_SIN: tl.constexpr = False, DOT_PREC: tl.constexpr = "ieee",
        USE_QK_L2NORM: tl.constexpr = False, L2_EPS: tl.constexpr = 1e-6,
    ):
        # FA: serial forward scan carrying S (K,BV); stores per-frame S_in (input
        # state, optional -- for the analytic backward) and S_out (post-frame
        # state, consumed by FB). No output projection here.
        i_nh = tl.program_id(0)
        i_v = tl.program_id(1)
        i_n = i_nh // H
        i_h = i_nh % H

        o_k = tl.arange(0, K)
        o_v = i_v * BV + tl.arange(0, BV)
        o_t = tl.arange(0, BT)

        b_S = tl.zeros([K, BV], dtype=tl.float32)
        if USE_INIT:
            p_h0 = h0 + i_nh * K * V + o_k[:, None] * V + o_v[None, :]
            b_S += tl.load(p_h0).to(tl.float32)

        for gi in range(0, NG):
            for f in range(0, G):
                fr = gi * G + f
                tok0 = fr * C
                base_qk = (i_n * T + tok0) * H * K + i_h * K
                base_v = (i_n * T + tok0) * H * V + i_h * V
                base_b = (i_n * T + tok0) * H + i_h
                if USE_DECAY:
                    p_lp = logP + (i_n * F + fr) * H * K + i_h * K + o_k
                    b_lp = tl.load(p_lp).to(tl.float32)
                    b_P = tl.exp(b_lp)
                    b_Pinv = tl.exp(-b_lp)

                if STORE_SIN:
                    p_si = s_in + ((i_n * H + i_h) * F + fr) * K * V \
                        + o_k[:, None] * V + o_v[None, :]
                    tl.store(p_si, b_S.to(s_in.dtype.element_ty))

                # ---- pass 1: S += (sum_c Kk_c^T R_c) / C ----
                b_dS = tl.zeros([K, BV], dtype=tl.float32)
                for ci in range(0, NC):
                    offs = ci * BT + o_t
                    m = offs < C
                    p_k = k + base_qk + offs[:, None] * (H * K) + o_k[None, :]
                    p_v = v + base_v + offs[:, None] * (H * V) + o_v[None, :]
                    p_b = beta + base_b + offs * H
                    b_k = tl.load(p_k, mask=m[:, None], other=0.0).to(tl.float32)
                    b_vv = tl.load(p_v, mask=m[:, None], other=0.0).to(tl.float32)
                    b_beta = tl.load(p_b, mask=m, other=0.0).to(tl.float32)
                    if USE_QK_L2NORM:
                        b_k, _, _ = _l2norm_fwd_tile(b_k, m, K, L2_EPS)
                    if USE_DECAY:
                        b_Kq = b_k * b_P[None, :]
                        b_Kk = b_k * b_Pinv[None, :]
                    else:
                        b_Kq = b_k
                        b_Kk = b_k
                    b_R = b_beta[:, None] * (
                        b_vv - tl.dot(b_Kq, b_S, input_precision=DOT_PREC))
                    b_R = tl.where(m[:, None], b_R, 0.0)
                    b_dS += tl.dot(tl.trans(b_Kk), b_R, input_precision=DOT_PREC)
                b_S += b_dS / C

                # store the post-frame OUTPUT state (before group-boundary decay).
                p_so = s_out + ((i_n * H + i_h) * F + fr) * K * V \
                    + o_k[:, None] * V + o_v[None, :]
                tl.store(p_so, b_S.to(s_out.dtype.element_ty))

            # group boundary: rescale the carry into the next group by P_last.
            if USE_DECAY and FINISH_GROUP:
                fr_last = gi * G + (G - 1)
                p_lpl = logP + (i_n * F + fr_last) * H * K + i_h * K + o_k
                b_lpl = tl.load(p_lpl).to(tl.float32)
                b_S = tl.exp(b_lpl)[:, None] * b_S

        if STORE_FINAL:
            p_ht = ht + i_nh * K * V + o_k[:, None] * V + o_v[None, :]
            tl.store(p_ht, b_S.to(ht.dtype.element_ty))


if _HAS_TRITON:

    # NOTE: NO @triton.autotune. With runtime shape dims, autotune re-benchmarks
    # (relaunches all configs) whenever it sees a new input SHAPE -- even though
    # the tuning key (K/V/BT) is fixed -- which stalls every new (F,N) training
    # step for seconds. Instead we pick num_warps/num_stages at launch (fixed
    # good defaults, env-overridable), so a new shape is a zero-cost cached call.
    @triton.jit(do_not_specialize=['N', 'T', 'F', 'C', 'NG', 'NC'])
    def _fda_fwd_out_kernel(
        q, logP, s_out, o,
        scale,
        N, T, H: tl.constexpr, F,
        K: tl.constexpr, V: tl.constexpr, C, G: tl.constexpr,
        BT: tl.constexpr, NC,
        USE_DECAY: tl.constexpr, DOT_PREC: tl.constexpr = "ieee",
        USE_QK_L2NORM: tl.constexpr = False, L2_EPS: tl.constexpr = 1e-6,
    ):
        # FB: one program per (n, h, FRAME); owns the FULL V. O_c = Qq_c @ S_out.
        i_nh = tl.program_id(0)
        fr = tl.program_id(1)
        i_n = i_nh // H
        i_h = i_nh % H

        o_k = tl.arange(0, K)
        o_v = tl.arange(0, V)
        o_t = tl.arange(0, BT)

        tok0 = fr * C
        base_qk = (i_n * T + tok0) * H * K + i_h * K
        base_v = (i_n * T + tok0) * H * V + i_h * V

        p_so = s_out + ((i_n * H + i_h) * F + fr) * K * V \
            + o_k[:, None] * V + o_v[None, :]
        b_S = tl.load(p_so).to(tl.float32)                    # (K,V)

        if USE_DECAY:
            p_lp = logP + (i_n * F + fr) * H * K + i_h * K + o_k
            b_P = tl.exp(tl.load(p_lp).to(tl.float32))        # (K,)

        for ci in range(0, NC):
            offs = ci * BT + o_t
            m = offs < C
            p_q = q + base_qk + offs[:, None] * (H * K) + o_k[None, :]
            b_q = tl.load(p_q, mask=m[:, None], other=0.0).to(tl.float32)
            if USE_QK_L2NORM:
                b_q, _, _ = _l2norm_fwd_tile(b_q, m, K, L2_EPS)
            b_q = b_q * scale
            if USE_DECAY:
                b_Qq = b_q * b_P[None, :]
            else:
                b_Qq = b_q
            b_O = tl.dot(b_Qq, b_S, input_precision=DOT_PREC)  # (BT,V)
            p_o = o + base_v + offs[:, None] * (H * V) + o_v[None, :]
            tl.store(p_o, b_O.to(o.dtype.element_ty), mask=m[:, None])


def _pick_bt(C):
    """Pick the C-tile size BT: power of two in [16, 64] (tl.dot needs dim>=16)."""
    b = 16
    while b < C and b < 64:
        b *= 2
    return b


def _pick_bv(V):
    """Pick the V-block size BV for the v2 forward grid's NV dimension.

    Smaller BV -> more programs (higher occupancy) but smaller ``tl.dot`` V-dim;
    the state is column-wise separable over V so any BV dividing V is correct.
    ``tl.dot`` needs each dim >= 16, so BV is a power of two in [16, V] dividing V.
    Override via ``FDA_FWD_BV`` (default 16 -> max parallelism).
    """
    bv = int(os.environ.get("FDA_FWD_BV", "16"))
    bv = max(16, bv)
    while V % bv != 0 and bv < V:
        bv *= 2
    return min(bv, V)


def fda_triton(
    q, k, v, beta, *, chunk_seq_length, frames_per_group, scale=None,
    g_frame=None, initial_state=None, output_final_state=False,
    dot_precision=None, return_states=False, qk_l2norm=False, l2norm_eps=1e-6,
    finish_group=True,
):
    """Triton forward for decay-aware frame-wise causal FDA (GPU only).

    Sub-chunked frame-recurrent kernel: a "chunk" is one FRAME, a running
    ``K x V`` state is streamed across frames, and the C tokens are tiled into
    blocks of ``BT in [16,64]``. No ``[CG,CG]`` tile is formed, so ``C``, ``G``,
    ``F`` are all unconstrained (arbitrary values work). Two variants
    (``FDA_FWD``): "split" (default; FA serial state scan + FB per-frame
    parallel output projection) and "fused" (single streaming kernel).

    Constraints (single K/V block, per-(n,h) program):
      * HV == H (no GVA), K and V loaded as single blocks (keep K, V <= 128);
      * ``tl.dot`` needs each dim >= 16 and ``tl.arange`` powers of two, so K, V
        must be >= 16 and powers of two. C / G / F are unconstrained.
    Validated against ``fda_naive`` / ``fda_recurrent``.
    """
    if not _HAS_TRITON:
        raise RuntimeError("triton is not available in this environment")
    assert q.is_cuda, "fda_triton requires CUDA tensors"
    N, T, H, K = q.shape
    Vd = v.shape[-1]
    C = int(chunk_seq_length)
    G = int(frames_per_group)
    assert T % C == 0
    F = T // C
    assert F % G == 0, (
        f"fda_triton requires F%G==0 (F={F}, G={G}); the public "
        f"fda entry pads frames to a multiple of G before calling.")
    NG = F // G

    # tl.dot needs each matmul dim >= 16; tl.arange needs powers of two. The
    # kernel only forms [BT,K]/[BT,V]/[K,V] tiles with BT in [16,64], so only K
    # and V are constrained; C / G / F are free.
    assert K >= 16 and Vd >= 16, (
        f"tl.dot needs K>=16 and V>=16: got K={K}, V={Vd}.")
    assert _is_pow2(K) and _is_pow2(Vd), (
        f"tl.arange needs powers of two: got K={K}, V={Vd}.")
    if scale is None:
        scale = K ** -0.5

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    beta = beta.contiguous()
    # Streaming supplies the cumulative log decay for one frame. Its carry
    # stays in group coordinates until the last frame, just as in the full scan.
    if not finish_group and (F != 1 or G != 1 or return_states):
        raise ValueError("An unfinished FDA group requires single-frame inference")
    use_decay = g_frame is not None
    if use_decay:
        logP = (g_frame if G == 1 else _group_cumlogdecay(g_frame, F, G)).contiguous()
    else:
        logP = q.new_empty(0)

    o = torch.empty(N, T, H, Vd, device=q.device, dtype=q.dtype)
    h0 = initial_state.contiguous() if initial_state is not None else q.new_empty(0)
    ht = torch.empty(N, H, K, Vd, device=q.device, dtype=torch.float32) \
        if output_final_state else q.new_empty(0)

    # Only backward needs the pre-update state for every frame.
    want_states = bool(return_states)
    states = torch.empty(N, H, F, K, Vd, device=q.device, dtype=torch.float32) \
        if want_states else q.new_empty(0)

    # tl.dot precision: fall back to the module-global default when unset.
    dot_prec = dot_precision if dot_precision is not None else _DEFAULT_DOT_PRECISION
    BT = _pick_bt(C)
    NC = (C + BT - 1) // BT
    # V-block the state grid: each program owns an independent [K,BV] state slice,
    # lifting the launch from (N*H,) to (N*H, NV) -> NV-fold more programs.
    BV = _pick_bv(Vd)
    NV = Vd // BV
    s_out = None  # per-frame output state; produced only by the split forward.
    # Two forward variants (numerically identical):
    #   * "split" (default): FA serial state scan (stores per-frame S_out, and
    #     S_in when states are wanted) -> FB per-frame parallel output projection
    #     (grid N*H,F). Peels the O=Qq@S_out projection off the serial path --
    #     the occupancy fix for large F / high feature dim.
    #   * "fused" (FDA_FWD=fused): the single streaming kernel.
    if os.environ.get("FDA_FWD", "split").lower() != "fused":
        # S_out (post-frame state) is always needed by FB; S_in only when the
        # backward wants states. Both [N,H,F,K,V] fp32.
        s_out = torch.empty(N, H, F, K, Vd, device=q.device, dtype=torch.float32)
        _fda_fwd_state_kernel[(N * H, NV)](
            q, k, v, beta, logP, h0, ht, states, s_out,
            float(scale),
            N=N, T=T, H=H, F=F, K=K, V=Vd, C=C, G=G, NG=NG, BT=BT, NC=NC,
            BV=BV, NV=NV,
            USE_DECAY=use_decay, USE_INIT=initial_state is not None,
            STORE_FINAL=output_final_state, STORE_SIN=want_states,
            FINISH_GROUP=finish_group,
            DOT_PREC=dot_prec,
            USE_QK_L2NORM=qk_l2norm, L2_EPS=l2norm_eps,
            num_warps=int(os.environ.get("FDA_FWD_WARPS", "4")),
            num_stages=int(os.environ.get("FDA_FWD_STAGES", "2")),
        )
        _fda_fwd_out_kernel[(N * H, F)](
            q, logP, s_out, o,
            float(scale),
            N=N, T=T, H=H, F=F, K=K, V=Vd, C=C, G=G, BT=BT, NC=NC,
            USE_DECAY=use_decay, DOT_PREC=dot_prec,
            USE_QK_L2NORM=qk_l2norm, L2_EPS=l2norm_eps,
            num_warps=int(os.environ.get("FDA_FWD_WARPS", "4")),
            num_stages=int(os.environ.get("FDA_FWD_STAGES", "2")),
        )
    else:
        _fda_fwd_kernel_v2[(N * H, NV)](
            q, k, v, beta, logP, o, h0, ht, states,
            float(scale),
            N=N, T=T, H=H, F=F, K=K, V=Vd, C=C, G=G, NG=NG, BT=BT, NC=NC,
            BV=BV, NV=NV,
            USE_DECAY=use_decay,
            USE_INIT=initial_state is not None,
            STORE_FINAL=output_final_state,
            STORE_STATES=want_states, FINISH_GROUP=finish_group,
            DOT_PREC=dot_prec,
            USE_QK_L2NORM=qk_l2norm, L2_EPS=l2norm_eps,
        )
    final = ht if output_final_state else None
    if return_states:
        # Also return per-frame OUTPUT states (s_out) when the split forward
        # produced them: the analytic backward reuses them to skip D2's pass-A
        # recompute. The fused forward path leaves s_out None.
        return o, final, (states if want_states else None), \
            (s_out if want_states else None)
    return o, final


# --------------------------------------------------------------------------- #
# Triton backward kernel v2 -- streaming FRAME-RECURRENT analytic backward      #
# --------------------------------------------------------------------------- #
# Twin of the v2 sub-chunked FORWARD (``_fda_fwd_kernel_v2`` /
# ``fda_recurrent``): reverse-scan the F frames, stream a running
# K x BV state-gradient ``dS``, and tile the C tokens into blocks of BT. NO
# ``[CG,CG]`` tile is ever formed, so C*G is unbounded -- this is the missing
# analytic backward for the large-C*G (CG > _MAX_CG) regime that previously fell
# back to autograd through the (F-step serial) torch twin.
#
# Forward recurrence (per frame fr = gi*G+f, tokens c in [0,C); "(.)"=elementwise):
#   Kq=k(.)P, Kk=k(.)Pinv, Qq=(q*scale)(.)P ;  P=exp(logP_f), Pinv=exp(-logP_f)
#   inner = Kq @ S_in ;  resid = v - inner ;  R = beta (.) resid
#   S_plus = S_in + (Kk^T R)/C ;  O = Qq @ S_plus
#   group end (f==G-1): S_next = P_last (.) S_plus ,  P_last = exp(logP_last)=P
#   otherwise           S_next = S_plus
# Reverse (carry dS = d(loss)/d(S_next), init = dht for the last frame else 0):
#   group end: dP_last += sum_V(dS (.) S_plus) ;  dS_plus = P_last (.) dS
#   else       dS_plus = dS
#   O:    dQq  = dO @ S_plus^T ;  dS_plus += Qq^T @ dO
#   S_plus=S_in+Kk^T R/C: dS_in = dS_plus ; dR = (Kk @ dS_plus)/C ; dKk = (R @ dS_plus^T)/C
#   R=beta(v-Kq S_in): dbeta_c = sum_V dR_c (.) resid_c (PER TOKEN) ; dv = beta (.) dR
#                      dinner = -(beta (.) dR) ; dKq = dinner @ S_in^T ; dS_in += Kq^T dinner
#   decay: dk = dKq(.)P + dKk(.)Pinv ; dq = dQq(.)P*scale
#          dlogP_f = sum_C(dKq(.)Kq - dKk(.)Kk + dQq(.)Qq) [+ dP_last(.)P_last if f==G-1]
#     -> reverse-cumsum dlogP over frames WITHIN the group gives d(g_frame).
#   beta is per token: its grad stays on each token (dbeta_c), so the effective
#   beta_f * lambda_c is differentiated w.r.t. both factors via the layer's fold.
# The grid is (N*H, NV): each program owns a [K,BV] V-slice of dS for the whole
# reverse scan. dv / ds0 are V-partitioned (direct store); dq/dk/dbeta/dg are
# V-reduced (linear in the per-block partials) so each block atomic-adds its
# partial into fp32 accumulators.
if _HAS_TRITON:

    # NOTE: NO @triton.autotune here. This kernel writes dq/dk/dbeta/dg via
    # tl.atomic_add (V-blocks reduce into shared accumulators). Autotune re-runs
    # the kernel on the SAME output buffers to time each config, so the atomic
    # adds would accumulate repeatedly and corrupt the result. We therefore pick
    # num_warps/num_stages at launch (env-tunable) and pre-zero the atomic
    # outputs on the host.
    @triton.jit(do_not_specialize=['N', 'T', 'F', 'C', 'NG', 'NC'])
    def _fda_bwd_recur_stream_kernel(
        q, k, v, beta, logP, states, do, dht,
        dq, dk, dv, dbeta, dg, ds0,
        scale,
        N, T, H: tl.constexpr, F,
        K: tl.constexpr, V: tl.constexpr, C, G: tl.constexpr,
        NG, BT: tl.constexpr, NC,
        BV: tl.constexpr, NV: tl.constexpr,
        USE_DECAY: tl.constexpr, USE_INIT: tl.constexpr, USE_DHT: tl.constexpr,
        DOT_PREC: tl.constexpr = "ieee",
    ):
        i_nh = tl.program_id(0)
        i_v = tl.program_id(1)
        i_n = i_nh // H
        i_h = i_nh % H

        o_k = tl.arange(0, K)
        o_v = i_v * BV + tl.arange(0, BV)                # this program's V-block
        o_t = tl.arange(0, BT)

        # running grad w.r.t. the state carried into the NEXT frame (K, BV).
        b_dS = tl.zeros([K, BV], dtype=tl.float32)
        if USE_DHT:
            p_dht = dht + i_nh * K * V + o_k[:, None] * V + o_v[None, :]
            b_dS += tl.load(p_dht).to(tl.float32)

        # reverse-cumsum accumulator for d(logP) over frames within a group (K,).
        b_acc = tl.zeros([K], dtype=tl.float32)

        for gi in range(NG - 1, -1, -1):
            # static frame loop: f is a compile-time constant so the
            # ``f == G-1`` (group-last) branches resolve in Python -- required so
            # b_dPlast / the reverse-cumsum reset are on a static path.
            for f in tl.static_range(G - 1, -1, -1):
                fr = gi * G + f
                tok0 = fr * C
                base_qk = (i_n * T + tok0) * H * K + i_h * K
                base_v = (i_n * T + tok0) * H * V + i_h * V
                base_b = (i_n * T + tok0) * H + i_h

                if USE_DECAY:
                    p_lp = logP + (i_n * F + fr) * H * K + i_h * K + o_k
                    b_lp = tl.load(p_lp).to(tl.float32)      # (K,) cumulative logP_f
                    b_P = tl.exp(b_lp)
                    b_Pinv = tl.exp(-b_lp)

                # frame INPUT state S_in : (K, BV) -- saved by the forward.
                p_st = states + ((i_n * H + i_h) * F + fr) * K * V \
                    + o_k[:, None] * V + o_v[None, :]
                b_Sin = tl.load(p_st).to(tl.float32)

                # ---- pass A: rebuild S_plus = S_in + (Kk^T R)/C ----
                b_Splus = b_Sin
                for ci in range(0, NC):
                    offs = ci * BT + o_t
                    m = offs < C
                    p_k = k + base_qk + offs[:, None] * (H * K) + o_k[None, :]
                    p_v = v + base_v + offs[:, None] * (H * V) + o_v[None, :]
                    p_b = beta + base_b + offs * H
                    b_k = tl.load(p_k, mask=m[:, None], other=0.0).to(tl.float32)
                    b_vv = tl.load(p_v, mask=m[:, None], other=0.0).to(tl.float32)
                    b_beta = tl.load(p_b, mask=m, other=0.0).to(tl.float32)
                    if USE_DECAY:
                        b_Kq = b_k * b_P[None, :]
                        b_Kk = b_k * b_Pinv[None, :]
                    else:
                        b_Kq = b_k
                        b_Kk = b_k
                    b_inner = tl.dot(b_Kq, b_Sin, input_precision=DOT_PREC)   # (BT,BV)
                    b_R = b_beta[:, None] * (b_vv - b_inner)
                    b_R = tl.where(m[:, None], b_R, 0.0)
                    b_Splus += tl.dot(tl.trans(b_Kk), b_R, input_precision=DOT_PREC) / C

                # ---- group-boundary decay undo: S_next = P_last (.) S_plus ----
                b_dSplus = b_dS
                if USE_DECAY:
                    if f == G - 1:
                        # P_last == exp(logP of this (group-last) frame) == b_P.
                        b_dPlast = tl.sum(b_dS * b_Splus, axis=1)            # (K,)
                        b_dSplus = b_P[:, None] * b_dS

                # ---- pass B: dQq -> dq/dlp ; accumulate dS_plus += Qq^T dO ----
                b_dlp = tl.zeros([K], dtype=tl.float32)
                for ci in range(0, NC):
                    offs = ci * BT + o_t
                    m = offs < C
                    p_q = q + base_qk + offs[:, None] * (H * K) + o_k[None, :]
                    p_do = do + base_v + offs[:, None] * (H * V) + o_v[None, :]
                    b_q = tl.load(p_q, mask=m[:, None], other=0.0).to(tl.float32) * scale
                    b_dO = tl.load(p_do, mask=m[:, None], other=0.0).to(tl.float32)
                    if USE_DECAY:
                        b_Qq = b_q * b_P[None, :]
                    else:
                        b_Qq = b_q
                    b_dQq = tl.dot(b_dO, tl.trans(b_Splus), input_precision=DOT_PREC)  # (BT,K)
                    b_dQq = tl.where(m[:, None], b_dQq, 0.0)
                    b_dSplus += tl.dot(tl.trans(b_Qq), b_dO, input_precision=DOT_PREC)
                    if USE_DECAY:
                        b_dq = b_dQq * b_P[None, :] * scale
                        b_dlp += tl.sum(b_dQq * b_Qq, axis=0)
                    else:
                        b_dq = b_dQq * scale
                    p_dq = dq + base_qk + offs[:, None] * (H * K) + o_k[None, :]
                    tl.atomic_add(p_dq, b_dq, mask=m[:, None])

                # ---- pass C: dR/dKk/dv/dKq -> dk/dv/dbeta/dlp ; dS_in ----
                b_dSin = b_dSplus
                for ci in range(0, NC):
                    offs = ci * BT + o_t
                    m = offs < C
                    p_k = k + base_qk + offs[:, None] * (H * K) + o_k[None, :]
                    p_v = v + base_v + offs[:, None] * (H * V) + o_v[None, :]
                    p_b = beta + base_b + offs * H
                    b_k = tl.load(p_k, mask=m[:, None], other=0.0).to(tl.float32)
                    b_vv = tl.load(p_v, mask=m[:, None], other=0.0).to(tl.float32)
                    b_beta = tl.load(p_b, mask=m, other=0.0).to(tl.float32)
                    if USE_DECAY:
                        b_Kq = b_k * b_P[None, :]
                        b_Kk = b_k * b_Pinv[None, :]
                    else:
                        b_Kq = b_k
                        b_Kk = b_k
                    b_inner = tl.dot(b_Kq, b_Sin, input_precision=DOT_PREC)   # (BT,BV)
                    b_resid = b_vv - b_inner
                    b_R = b_beta[:, None] * b_resid                          # (BT,BV)
                    b_R = tl.where(m[:, None], b_R, 0.0)
                    # dR only flows through S_plus = S_in + Kk^T R / C.
                    b_dR = tl.dot(b_Kk, b_dSplus, input_precision=DOT_PREC) / C  # (BT,BV)
                    b_dR = tl.where(m[:, None], b_dR, 0.0)
                    b_dKk = tl.dot(b_R, tl.trans(b_dSplus),
                                   input_precision=DOT_PREC) / C            # (BT,K)
                    # dbeta PER TOKEN: dL/dbeta_c = sum_V dR_c (.) resid_c. This
                    # program owns only a V-BLOCK, so atomic-add its partial into
                    # each token's dbeta slot (V-blocks reduce). lambda_c == 1 =>
                    # the frame sum recovers the old frame-constant dbeta.
                    b_dbeta_tok = tl.sum(tl.where(m[:, None], b_dR * b_resid, 0.0), axis=1)  # (BT,)
                    tl.atomic_add(dbeta + base_b + offs * H, b_dbeta_tok, mask=m)
                    b_dresid = b_beta[:, None] * b_dR
                    b_dv = b_dresid                                          # (BT,BV)
                    b_dinner = -b_dresid
                    b_dKq = tl.dot(b_dinner, tl.trans(b_Sin),
                                   input_precision=DOT_PREC)                # (BT,K)
                    b_dSin += tl.dot(tl.trans(b_Kq), b_dinner,
                                     input_precision=DOT_PREC)
                    if USE_DECAY:
                        b_dk = b_dKq * b_P[None, :] + b_dKk * b_Pinv[None, :]
                        b_dlp += tl.sum(b_dKq * b_Kq - b_dKk * b_Kk, axis=0)
                    else:
                        b_dk = b_dKq + b_dKk
                    p_dk = dk + base_qk + offs[:, None] * (H * K) + o_k[None, :]
                    p_dv = dv + base_v + offs[:, None] * (H * V) + o_v[None, :]
                    tl.atomic_add(p_dk, b_dk, mask=m[:, None])
                    tl.store(p_dv, b_dv.to(dv.dtype.element_ty), mask=m[:, None])

                # (dbeta was atomic-added PER TOKEN inside pass C above.)

                # d(g_frame): fold dP_last into last frame's dlp, reverse-cumsum
                # over frames within the group (reset acc at the group-last frame).
                if USE_DECAY:
                    if f == G - 1:
                        b_acc = b_dPlast * b_P                # reset + fold dP_last
                    b_acc += b_dlp
                    tl.atomic_add(dg + (i_n * F + fr) * H * K + i_h * K + o_k, b_acc)

                b_dS = b_dSin

        if USE_INIT:
            p_ds0 = ds0 + i_nh * K * V + o_k[:, None] * V + o_v[None, :]
            tl.store(p_ds0, b_dS.to(ds0.dtype.element_ty))


# --------------------------------------------------------------------------- #
# Triton backward v2b -- SPLIT streaming recurrent backward (max parallelism)   #
# --------------------------------------------------------------------------- #
# The single-kernel v2 above is serial over frames on a grid of only (N*H, NV)
# programs -- the occupancy bottleneck. But the ONLY truly serial dependency is
# the running state-gradient dS: its per-frame update
#       dS_plus = decay(dS) + Qq^T dO        (pass B)
#       dS_in   = dS_plus  + Kq^T dinner     (pass C, carried to earlier frame)
# depends on q/k/beta/dO/logP but NOT on the forward state S_in. Every per-token
# gradient (dq/dk/dv/dbeta/dlp) is, given that frame's dS_plus, INDEPENDENT
# across frames. So we split into:
#   * kernel D1 (serial, lean): reverse-scan frames, carry dS, STORE dS_plus for
#     every frame, write ds0. Grid (N*H, NV). ~3*NC dots/frame (no forward-state
#     reload, no per-token grads) -> the serial critical path is much shorter.
#   * kernel D2 (parallel): grid (N*H, F) -- one program per (n,h,FRAME), each
#     owning the FULL V. It reloads S_in + dS_plus and emits dq/dk/dv/dbeta/dlp
#     for its frame. Frames never overlap -> NO atomics. F-fold more programs.
# dg's within-group reverse-cumsum over dlp is done in torch on the host (cheap).
if _HAS_TRITON:

    @triton.jit(do_not_specialize=['N', 'T', 'F', 'C', 'NG', 'NC'])
    def _fda_bwd_dstate_kernel(
        q, k, beta, logP, do, dht,
        dsplus, ds0,
        scale,
        N, T, H: tl.constexpr, F,
        K: tl.constexpr, V: tl.constexpr, C, G: tl.constexpr,
        NG, BT: tl.constexpr, NC,
        BV: tl.constexpr, NV: tl.constexpr,
        USE_DECAY: tl.constexpr, USE_INIT: tl.constexpr, USE_DHT: tl.constexpr,
        DOT_PREC: tl.constexpr = "ieee",
        USE_QK_L2NORM: tl.constexpr = False, L2_EPS: tl.constexpr = 1e-6,
    ):
        # D1: serial reverse scan carrying dS (K,BV); stores per-frame dS_plus.
        i_nh = tl.program_id(0)
        i_v = tl.program_id(1)
        i_n = i_nh // H
        i_h = i_nh % H

        o_k = tl.arange(0, K)
        o_v = i_v * BV + tl.arange(0, BV)
        o_t = tl.arange(0, BT)

        b_dS = tl.zeros([K, BV], dtype=tl.float32)
        if USE_DHT:
            p_dht = dht + i_nh * K * V + o_k[:, None] * V + o_v[None, :]
            b_dS += tl.load(p_dht).to(tl.float32)

        for gi in range(NG - 1, -1, -1):
            for f in tl.static_range(G - 1, -1, -1):
                fr = gi * G + f
                tok0 = fr * C
                base_qk = (i_n * T + tok0) * H * K + i_h * K
                base_v = (i_n * T + tok0) * H * V + i_h * V
                base_b = (i_n * T + tok0) * H + i_h

                if USE_DECAY:
                    p_lp = logP + (i_n * F + fr) * H * K + i_h * K + o_k
                    b_lp = tl.load(p_lp).to(tl.float32)
                    b_P = tl.exp(b_lp)
                    b_Pinv = tl.exp(-b_lp)

                # ---- group-boundary decay: dS_plus = P_last (.) dS (f==G-1) ----
                b_dSplus = b_dS
                if USE_DECAY:
                    if f == G - 1:
                        b_dSplus = b_P[:, None] * b_dS

                # ---- pass B: dS_plus += Qq^T dO  (accumulate over C tiles) ----
                for ci in range(0, NC):
                    offs = ci * BT + o_t
                    m = offs < C
                    p_q = q + base_qk + offs[:, None] * (H * K) + o_k[None, :]
                    p_do = do + base_v + offs[:, None] * (H * V) + o_v[None, :]
                    b_q = tl.load(p_q, mask=m[:, None], other=0.0).to(tl.float32)
                    b_dO = tl.load(p_do, mask=m[:, None], other=0.0).to(tl.float32)
                    if USE_QK_L2NORM:
                        b_q, _, _ = _l2norm_fwd_tile(b_q, m, K, L2_EPS)
                    b_q = b_q * scale
                    if USE_DECAY:
                        b_Qq = b_q * b_P[None, :]
                    else:
                        b_Qq = b_q
                    b_dSplus += tl.dot(tl.trans(b_Qq), b_dO, input_precision=DOT_PREC)

                # persist dS_plus for this frame (consumed by D2).
                p_dsp = dsplus + ((i_n * H + i_h) * F + fr) * K * V \
                    + o_k[:, None] * V + o_v[None, :]
                tl.store(p_dsp, b_dSplus.to(dsplus.dtype.element_ty))

                # ---- pass C (state part only): dS_in = dS_plus + Kq^T dinner ----
                b_dSin = b_dSplus
                for ci in range(0, NC):
                    offs = ci * BT + o_t
                    m = offs < C
                    p_k = k + base_qk + offs[:, None] * (H * K) + o_k[None, :]
                    p_b = beta + base_b + offs * H
                    b_k = tl.load(p_k, mask=m[:, None], other=0.0).to(tl.float32)
                    b_beta = tl.load(p_b, mask=m, other=0.0).to(tl.float32)
                    if USE_QK_L2NORM:
                        b_k, _, _ = _l2norm_fwd_tile(b_k, m, K, L2_EPS)
                    if USE_DECAY:
                        b_Kq = b_k * b_P[None, :]
                        b_Kk = b_k * b_Pinv[None, :]
                    else:
                        b_Kq = b_k
                        b_Kk = b_k
                    # dR flows through S_plus = S_in + Kk^T R / C -> dinner = -beta*dR
                    b_dR = tl.dot(b_Kk, b_dSplus, input_precision=DOT_PREC) / C
                    b_dR = tl.where(m[:, None], b_dR, 0.0)
                    b_dinner = -(b_beta[:, None] * b_dR)
                    b_dSin += tl.dot(tl.trans(b_Kq), b_dinner, input_precision=DOT_PREC)

                b_dS = b_dSin

        if USE_INIT:
            p_ds0 = ds0 + i_nh * K * V + o_k[:, None] * V + o_v[None, :]
            tl.store(p_ds0, b_dS.to(ds0.dtype.element_ty))


if _HAS_TRITON:

    # NOTE: NO @triton.autotune (same rationale as _fda_fwd_out_kernel):
    # runtime shape dims make autotune re-bench per new shape. Fixed launch-time
    # num_warps/num_stages (env-overridable) keep new shapes zero-cost.
    @triton.jit(do_not_specialize=['N', 'T', 'F', 'C', 'NG', 'NC'])
    def _fda_bwd_grad_kernel(
        q, k, v, beta, logP, states, s_out, dsplus, do,
        dq, dk, dv, dbeta, dlp,
        scale,
        N, T, H: tl.constexpr, F,
        K: tl.constexpr, V: tl.constexpr, C, G: tl.constexpr,
        NG, BT: tl.constexpr, NC,
        USE_DECAY: tl.constexpr, DOT_PREC: tl.constexpr = "ieee",
        USE_QK_L2NORM: tl.constexpr = False, L2_EPS: tl.constexpr = 1e-6,
        HAS_SOUT: tl.constexpr = False,
    ):
        # D2: one program per (n, h, FRAME); owns the FULL V (single [K,V] tile).
        # Independent across frames -> no atomics. Emits dq/dk/dv/dbeta and the
        # per-frame dlp (reverse-cumsum -> dg is done on the host).
        i_nh = tl.program_id(0)
        fr = tl.program_id(1)
        i_n = i_nh // H
        i_h = i_nh % H

        o_k = tl.arange(0, K)
        o_v = tl.arange(0, V)
        o_t = tl.arange(0, BT)

        tok0 = fr * C
        base_qk = (i_n * T + tok0) * H * K + i_h * K
        base_v = (i_n * T + tok0) * H * V + i_h * V
        base_b = (i_n * T + tok0) * H + i_h

        if USE_DECAY:
            p_lp = logP + (i_n * F + fr) * H * K + i_h * K + o_k
            b_lp = tl.load(p_lp).to(tl.float32)
            b_P = tl.exp(b_lp)
            b_Pinv = tl.exp(-b_lp)

        # frame INPUT state S_in and this frame's dS_plus (both [K,V] fp32).
        p_st = states + ((i_n * H + i_h) * F + fr) * K * V \
            + o_k[:, None] * V + o_v[None, :]
        b_Sin = tl.load(p_st).to(tl.float32)
        p_dsp = dsplus + ((i_n * H + i_h) * F + fr) * K * V \
            + o_k[:, None] * V + o_v[None, :]
        b_dSplus = tl.load(p_dsp).to(tl.float32)

        # ---- forward state S_plus (state INCLUDING this frame) ----
        # Needed as a VALUE by dQq = dO @ S_plus^T and the group-last dlp fold.
        # The forward (FA) already computed it as ``s_out``; reuse it directly
        # when available (HAS_SOUT) instead of the redundant pass-A recompute.
        if HAS_SOUT:
            p_so = s_out + ((i_n * H + i_h) * F + fr) * K * V \
                + o_k[:, None] * V + o_v[None, :]
            b_Splus = tl.load(p_so).to(tl.float32)
        else:
            b_Splus = b_Sin
            for ci in range(0, NC):
                offs = ci * BT + o_t
                m = offs < C
                p_k = k + base_qk + offs[:, None] * (H * K) + o_k[None, :]
                p_v = v + base_v + offs[:, None] * (H * V) + o_v[None, :]
                p_b = beta + base_b + offs * H
                b_k = tl.load(p_k, mask=m[:, None], other=0.0).to(tl.float32)
                b_vv = tl.load(p_v, mask=m[:, None], other=0.0).to(tl.float32)
                b_beta = tl.load(p_b, mask=m, other=0.0).to(tl.float32)
                if USE_QK_L2NORM:
                    b_k, _, _ = _l2norm_fwd_tile(b_k, m, K, L2_EPS)
                if USE_DECAY:
                    b_Kq = b_k * b_P[None, :]
                    b_Kk = b_k * b_Pinv[None, :]
                else:
                    b_Kq = b_k
                    b_Kk = b_k
                b_inner = tl.dot(b_Kq, b_Sin, input_precision=DOT_PREC)
                b_R = b_beta[:, None] * (b_vv - b_inner)
                b_R = tl.where(m[:, None], b_R, 0.0)
                b_Splus += tl.dot(tl.trans(b_Kk), b_R, input_precision=DOT_PREC) / C

        b_dlp = tl.zeros([K], dtype=tl.float32)
        # b_dOut = sum_c Qq_c^T dO_c (K,V): the output term added to dS_plus by
        # THIS frame. Needed to recover the pre-output decayed carry for the
        # group-last dlogP_last fold: P (.) dS_carry = dS_plus - b_dOut.
        b_dOut = tl.zeros([K, V], dtype=tl.float32)
        for ci in range(0, NC):
            offs = ci * BT + o_t
            m = offs < C
            p_q = q + base_qk + offs[:, None] * (H * K) + o_k[None, :]
            p_k = k + base_qk + offs[:, None] * (H * K) + o_k[None, :]
            p_v = v + base_v + offs[:, None] * (H * V) + o_v[None, :]
            p_b = beta + base_b + offs * H
            p_do = do + base_v + offs[:, None] * (H * V) + o_v[None, :]
            b_q = tl.load(p_q, mask=m[:, None], other=0.0).to(tl.float32)
            b_k = tl.load(p_k, mask=m[:, None], other=0.0).to(tl.float32)
            b_vv = tl.load(p_v, mask=m[:, None], other=0.0).to(tl.float32)
            b_beta = tl.load(p_b, mask=m, other=0.0).to(tl.float32)
            b_dO = tl.load(p_do, mask=m[:, None], other=0.0).to(tl.float32)
            if USE_QK_L2NORM:
                # normalize q/k; keep (xhat, inv, big) for the backward VJP.
                b_qh, b_qinv, b_qbig = _l2norm_fwd_tile(b_q, m, K, L2_EPS)
                b_kh, b_kinv, b_kbig = _l2norm_fwd_tile(b_k, m, K, L2_EPS)
                b_q = b_qh
                b_k = b_kh
            b_q = b_q * scale
            if USE_DECAY:
                b_Qq = b_q * b_P[None, :]
                b_Kq = b_k * b_P[None, :]
                b_Kk = b_k * b_Pinv[None, :]
            else:
                b_Qq = b_q
                b_Kq = b_k
                b_Kk = b_k

            # O = Qq @ S_plus : dQq = dO @ S_plus^T  (S_plus is the forward VALUE)
            b_dQq = tl.dot(b_dO, tl.trans(b_Splus), input_precision=DOT_PREC)  # (BT,K)
            b_dQq = tl.where(m[:, None], b_dQq, 0.0)
            if USE_DECAY:
                b_dOut += tl.dot(tl.trans(b_Qq), b_dO, input_precision=DOT_PREC)

            # R = beta (v - Kq S_in) ; dR through S_plus = S_in + Kk^T R / C
            b_inner = tl.dot(b_Kq, b_Sin, input_precision=DOT_PREC)   # (BT,V)
            b_resid = b_vv - b_inner
            b_dR = tl.dot(b_Kk, b_dSplus, input_precision=DOT_PREC) / C
            b_dR = tl.where(m[:, None], b_dR, 0.0)
            b_dKk = tl.dot(b_beta[:, None] * b_resid, tl.trans(b_dSplus),
                           input_precision=DOT_PREC) / C             # (BT,K)
            # dL/dbeta_c = sum_V dR_c (.) resid_c -- PER TOKEN (no frame collapse):
            # each of the C tokens keeps its own gradient. This program owns the
            # FULL V and the whole frame, so a plain masked store per token is
            # correct. Under the lambda fold (beta_eff = beta_f * lambda_c),
            # autograd splits this into d beta_f and d lambda_c; lambda_c == 1
            # recovers the old frame-constant dbeta (== sum_c of these token grads).
            b_dbeta_tok = tl.sum(tl.where(m[:, None], b_dR * b_resid, 0.0), axis=1)  # (BT,)
            p_db = dbeta + base_b + offs * H
            tl.store(p_db, b_dbeta_tok.to(dbeta.dtype.element_ty), mask=m)
            b_dresid = b_beta[:, None] * b_dR
            b_dv = b_dresid
            b_dinner = -b_dresid
            b_dKq = tl.dot(b_dinner, tl.trans(b_Sin), input_precision=DOT_PREC)  # (BT,K)

            if USE_DECAY:
                b_dq = b_dQq * b_P[None, :] * scale
                b_dk = b_dKq * b_P[None, :] + b_dKk * b_Pinv[None, :]
                b_dlp += tl.sum(b_dKq * b_Kq - b_dKk * b_Kk + b_dQq * b_Qq, axis=0)
            else:
                b_dq = b_dQq * scale
                b_dk = b_dKq + b_dKk

            if USE_QK_L2NORM:
                # b_dq/b_dk are dL/d(normalized q,k); map back to raw q,k via the
                # L2-norm VJP (uses the forward xhat/inv/big captured above).
                b_dq = _l2norm_bwd_tile(b_qh, b_qinv, b_qbig, b_dq, m)
                b_dk = _l2norm_bwd_tile(b_kh, b_kinv, b_kbig, b_dk, m)

            p_dq = dq + base_qk + offs[:, None] * (H * K) + o_k[None, :]
            p_dk = dk + base_qk + offs[:, None] * (H * K) + o_k[None, :]
            p_dv = dv + base_v + offs[:, None] * (H * V) + o_v[None, :]
            tl.store(p_dq, b_dq.to(dq.dtype.element_ty), mask=m[:, None])
            tl.store(p_dk, b_dk.to(dk.dtype.element_ty), mask=m[:, None])
            tl.store(p_dv, b_dv.to(dv.dtype.element_ty), mask=m[:, None])

        # (dbeta was stored PER TOKEN inside the loop above.)

        # per-frame dlp (K,). For a GROUP-LAST frame we must also fold the
        # decay-of-state term dlogP_last = sum_V(dS_plus (.) S_plus) [derivation:
        # S_next = exp(logP_last)(.)S_plus => dL/dlogP_last = sum_V(dS_plus(.)S_plus)].
        # b_Splus (the forward state incl. this frame) was already rebuilt in
        # pass A. The host then reverse-cumsums dlp within each group -> d(g_frame).
        if USE_DECAY:
            is_glast = (fr % G) == (G - 1)
            if is_glast:
                # P (.) dS_carry = dS_plus - b_dOut  (subtract this frame's own
                # output term). dlogP_last = sum_V((P(.)dS_carry) (.) S_plus).
                b_dlp += tl.sum((b_dSplus - b_dOut) * b_Splus, axis=1)
            tl.store(dlp + (i_n * F + fr) * H * K + i_h * K + o_k,
                     b_dlp.to(dlp.dtype.element_ty))


def _fda_triton_bwd(
    q, k, v, beta, g_frame, initial_state, do, dht, *,
    scale, chunk_seq_length, frames_per_group, output_final_state,
    dot_precision=None, states=None, s_out=None, qk_l2norm=False, l2norm_eps=1e-6,
):
    """Analytic Triton backward for ``fda`` (GPU only).

    Streaming reverse scan over FRAMES (no ``[CG,CG]`` tile -> C/G/F unbounded).
    Reuses per-FRAME INPUT states ``[N,H,F,K,V]`` handed in from the forward
    pass. When ``states`` is ``None`` they are recomputed via a
    forward-store pass. Two variants (``FDA_BWD``): "split" (default; D1
    serial dS carry + D2 per-frame parallel grads) and "fused" (single kernel).
    """
    if not _HAS_TRITON:
        raise RuntimeError("triton is not available in this environment")
    assert q.is_cuda, "_fda_triton_bwd requires CUDA tensors"
    N, T, H, K = q.shape
    Vd = v.shape[-1]
    C = int(chunk_seq_length)
    G = int(frames_per_group)
    F = T // C
    NG = F // G
    if scale is None:
        scale = K ** -0.5

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    beta = beta.contiguous()
    do = do.contiguous()
    use_decay = g_frame is not None
    logP = _group_cumlogdecay(g_frame, F, G).contiguous() if use_decay \
        else q.new_empty(0)

    # tl.dot precision: keep it identical to the forward that produced ``o``.
    dot_prec = dot_precision if dot_precision is not None else _DEFAULT_DOT_PRECISION
    h0 = initial_state.contiguous() if initial_state is not None else q.new_empty(0)

    if True:
        BT = _pick_bt(C)
        NC = (C + BT - 1) // BT
        BV = _pick_bv(Vd)
        NV = Vd // BV
        # per-FRAME INPUT states: reuse the forward's if given, else recompute.
        if states is None:
            states = torch.empty(N, H, F, K, Vd, device=q.device, dtype=torch.float32)
            o_scratch = torch.empty(N, T, H, Vd, device=q.device, dtype=q.dtype)
            _fda_fwd_kernel_v2[(N * H, NV)](
                q, k, v, beta, logP, o_scratch, h0, q.new_empty(0), states,
                float(scale),
                N=N, T=T, H=H, F=F, K=K, V=Vd, C=C, G=G, NG=NG, BT=BT, NC=NC,
                BV=BV, NV=NV,
                USE_DECAY=use_decay, USE_INIT=initial_state is not None,
                STORE_FINAL=False, STORE_STATES=True, DOT_PREC=dot_prec,
                USE_QK_L2NORM=qk_l2norm, L2_EPS=l2norm_eps,
            )
        else:
            states = states.contiguous()

        # Per-frame OUTPUT states from the forward let D2 skip its pass-A
        # recompute of S_plus. Absent (standalone recompute) -> D2 rebuilds them.
        has_sout = s_out is not None
        s_out_t = s_out.contiguous() if has_sout else q.new_empty(0)

        use_dht = output_final_state and (dht is not None)
        dht_t = dht.contiguous() if use_dht else q.new_empty(0)
        ds0 = torch.empty(N, H, K, Vd, device=q.device, dtype=torch.float32) \
            if initial_state is not None else q.new_empty(0)

        # Two v2 backward variants (numerically identical, same step math):
        #   * "split" (default): D1 serial dS carry (grid N*H,NV) -> stores
        #     per-frame dS_plus -> D2 per-frame parallel grads (grid N*H,F, NO
        #     atomics). Max parallelism; the fix for low occupancy at large F.
        #   * "fused" (FDA_BWD=fused): the single streaming kernel above.
        # The fused kernel V-reduces dq/dk via atomic_add, which is INCOMPATIBLE
        # with the nonlinear q/k L2-norm VJP (the projection term needs the full
        # V-summed dq/dk, not per-V-block partials). So force split for l2norm.
        want_fused = os.environ.get("FDA_BWD", "split").lower() == "fused"
        if want_fused and qk_l2norm:
            want_fused = False
        # The fused kernel's tl.atomic_add makes the V-block reduction order into
        # dq/dk/dbeta/dg depend on block scheduling, so it can never be bit-
        # reproducible across runs. The default split path has no atomics, so
        # downgrade instead of silently losing determinism (this is the only
        # non-determinism knob on the FDA side; torch's warn_only mechanism does
        # not see triton kernels at all).
        if want_fused and torch.are_deterministic_algorithms_enabled():
            global _WARNED_FDA_FUSED_DETERMINISTIC
            if not _WARNED_FDA_FUSED_DETERMINISTIC:
                _WARNED_FDA_FUSED_DETERMINISTIC = True
                print(
                    "WARNING: FDA_BWD=fused is not reproducible (atomic_add "
                    "reduction); falling back to the atomic-free split backward "
                    "because deterministic algorithms are enabled.",
                    flush=True,
                )
            want_fused = False
        if want_fused:
            # dq/dk/dbeta/dg are V-reduced via atomic_add -> must start at zero.
            dq = torch.zeros_like(q)
            dk = torch.zeros_like(k)
            dv = torch.empty_like(v)
            dbeta = torch.zeros_like(beta)
            dg = torch.zeros_like(g_frame) if use_decay else q.new_empty(0)
            _fda_bwd_recur_stream_kernel[(N * H, NV)](
                q, k, v, beta, logP, states, do, dht_t,
                dq, dk, dv, dbeta, dg, ds0,
                float(scale),
                N=N, T=T, H=H, F=F, K=K, V=Vd, C=C, G=G, NG=NG, BT=BT, NC=NC,
                BV=BV, NV=NV,
                USE_DECAY=use_decay, USE_INIT=initial_state is not None,
                USE_DHT=use_dht, DOT_PREC=dot_prec,
                num_warps=int(os.environ.get("FDA_BWD_WARPS", "4")),
                num_stages=int(os.environ.get("FDA_BWD_STAGES", "2")),
            )
            return (dq, dk, dv, dbeta,
                    (dg if use_decay else None),
                    (ds0 if initial_state is not None else None))

        # --- split path ---
        # D1: serial reverse scan, carry dS, store per-frame dS_plus + ds0.
        dsplus = torch.empty(N, H, F, K, Vd, device=q.device, dtype=torch.float32)
        _fda_bwd_dstate_kernel[(N * H, NV)](
            q, k, beta, logP, do, dht_t,
            dsplus, ds0,
            float(scale),
            N=N, T=T, H=H, F=F, K=K, V=Vd, C=C, G=G, NG=NG, BT=BT, NC=NC,
            BV=BV, NV=NV,
            USE_DECAY=use_decay, USE_INIT=initial_state is not None,
            USE_DHT=use_dht, DOT_PREC=dot_prec,
            USE_QK_L2NORM=qk_l2norm, L2_EPS=l2norm_eps,
            num_warps=int(os.environ.get("FDA_BWD_WARPS", "4")),
            num_stages=int(os.environ.get("FDA_BWD_STAGES", "2")),
        )
        # D2: per-frame parallel grads (grid N*H,F). No overlap -> plain stores.
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        dbeta = torch.empty_like(beta)
        # dlp: per-frame d(logP_f); host reverse-cumsums within groups -> dg.
        dlp = torch.empty(N, F, H, K, device=q.device, dtype=torch.float32) \
            if use_decay else q.new_empty(0)
        _fda_bwd_grad_kernel[(N * H, F)](
            q, k, v, beta, logP, states, s_out_t, dsplus, do,
            dq, dk, dv, dbeta, dlp,
            float(scale),
            N=N, T=T, H=H, F=F, K=K, V=Vd, C=C, G=G, NG=NG, BT=BT, NC=NC,
            USE_DECAY=use_decay, DOT_PREC=dot_prec,
            USE_QK_L2NORM=qk_l2norm, L2_EPS=l2norm_eps,
            HAS_SOUT=has_sout,
            num_warps=int(os.environ.get("FDA_BWD_WARPS", "4")),
            # TF32x3's expanded dot pipeline can exceed per-block shared memory at 2 stages.
            num_stages=int(os.environ.get(
                "FDA_BWD_STAGES", "1" if dot_prec == "tf32x3" else "2"
            )),
        )
        # dbeta is now written PER TOKEN (each frame's C tokens keep their own
        # gradient) -- no host-side token-0 masking.
        if use_decay:
            # d(g_frame): logP_f = cumsum_{j<=f} g_j within a group, so
            # d g_j = sum_{f>=j} dlp_f  (reverse-cumsum over frames per group).
            dlp_g = dlp.view(N, NG, G, H, K)
            dg = dlp_g.flip(2).cumsum(2).flip(2).reshape(N, F, H, K).contiguous()
        else:
            dg = q.new_empty(0)
        return (dq, dk, dv, dbeta,
                (dg if use_decay else None),
                (ds0 if initial_state is not None else None))

# --------------------------------------------------------------------------- #
# Autograd: fast (Triton) forward + analytic backward                           #
# --------------------------------------------------------------------------- #
class FDAFunction(torch.autograd.Function):
    """Save frame inputs only for the analytic Triton backward pass."""

    @staticmethod
    def forward(ctx, q, k, v, beta, g_frame, initial_state,
                scale, chunk_seq_length, frames_per_group, output_final_state,
                qk_l2norm, l2norm_eps, dot_precision):
        C = int(chunk_seq_length)
        G = int(frames_per_group)
        dot_precision = _DEFAULT_DOT_PRECISION if dot_precision is None else dot_precision
        ctx.dot_precision = dot_precision
        if scale is None:
            scale = q.shape[-1] ** -0.5
        o, S, states, s_out = fda_triton(
            q, k, v, beta,
            chunk_seq_length=C, frames_per_group=G, scale=scale,
            g_frame=g_frame, initial_state=initial_state,
            output_final_state=output_final_state, return_states=True,
            dot_precision=dot_precision,
            qk_l2norm=qk_l2norm, l2norm_eps=l2norm_eps,
        )
        ctx.save_for_backward(q, k, v, beta, g_frame, initial_state, states, s_out)
        ctx.scale = float(scale)
        ctx.C = C
        ctx.G = G
        ctx.output_final_state = output_final_state
        ctx.qk_l2norm = qk_l2norm
        ctx.l2norm_eps = l2norm_eps
        # ``S`` is None when output_final_state is False -> return None output.
        return o, S

    @staticmethod
    def backward(ctx, do, dS):
        q, k, v, beta, g_frame, initial_state, states, s_out = ctx.saved_tensors
        grads = _fda_triton_bwd(
            q, k, v, beta, g_frame, initial_state, do.contiguous(), dS,
            scale=ctx.scale, chunk_seq_length=ctx.C,
            frames_per_group=ctx.G, output_final_state=ctx.output_final_state,
            states=states, s_out=s_out, dot_precision=ctx.dot_precision,
            qk_l2norm=ctx.qk_l2norm, l2norm_eps=ctx.l2norm_eps,
        )
        return tuple(g if needed else None for g, needed in
                     zip(grads, ctx.needs_input_grad)) + (None,) * 7


def fda(
    q, k, v, beta, *, chunk_seq_length, frames_per_group, scale=None,
    g_frame=None, initial_state=None, output_final_state=False,
    qk_l2norm=False, l2norm_eps=1e-6, dot_precision=None, use_torch=False, finish_group=True,
):
    """Run FDA, optionally returning the state for the next video frame."""
    if dot_precision is not None and dot_precision not in ("ieee", "tf32", "tf32x3"):
        raise ValueError(f"Invalid FDA dot_precision: {dot_precision!r}")
    N, T, H, K = q.shape
    C = int(chunk_seq_length)
    G = int(frames_per_group)
    assert T % C == 0, f"T={T} must be a multiple of tokens-per-frame C={C}."
    F = T // C

    # --- frame padding: lift the F % G == 0 constraint (A) ---------------- #
    # A frame-group is G frames; the kernels loop ``for f in range(G)`` and reset
    # the running state at each group start. When F is not a multiple of G, pad
    # the sequence with ``pad`` trailing frames so F+pad is a multiple of G.
    # Padded frames use beta=0 and g=0, which is an EXACT no-op on the state
    # recurrence: R = beta (.) (v - Kq S) = 0 -> S unchanged; g=0 -> no decay.
    # Because padding is causal (appended at the end), it cannot affect any real
    # frame's output or the final state, so we simply slice the pad away after.
    pad = (-F) % G
    if pad:
        Tp = pad * C
        q = torch.cat([q, q.new_zeros(N, Tp, H, K)], dim=1)
        k = torch.cat([k, k.new_zeros(N, Tp, H, K)], dim=1)
        v = torch.cat([v, v.new_zeros(N, Tp, H, v.shape[-1])], dim=1)
        # beta=0 on padded tokens -> zero delta update (no-op frame).
        beta = torch.cat([beta, beta.new_zeros(N, Tp, H)], dim=1)
        if g_frame is not None:
            # g_frame is (N,F,H,K) per FRAME; pad with 0 (no decay on pad frames).
            g_frame = torch.cat(
                [g_frame, g_frame.new_zeros(N, pad, H, K)], dim=1)

    inputs = (q, k, v, beta, g_frame, initial_state)
    # Autograd.Function.forward itself always runs with gradient recording off.
    if use_torch:
        # Match the native FP32 accumulator and retain the BF16 decay prefix.
        with torch.autocast(device_type=q.device.type, enabled=False):
            o, S = fda_recurrent(
                q.float(), k.float(), v.float(), beta.float(), chunk_seq_length=C,
                frames_per_group=G, scale=scale, g_frame=g_frame, initial_state=initial_state,
                output_final_state=output_final_state, qk_l2norm=qk_l2norm,
                l2norm_eps=l2norm_eps, finish_group=finish_group,
            )
            o = o.to(q.dtype)
    elif torch.is_grad_enabled() and any(x is not None and x.requires_grad for x in inputs):
        if not finish_group:
            raise ValueError("An unfinished FDA group requires single-frame inference")
        o, S = FDAFunction.apply(
            *inputs, scale, C, G, output_final_state, qk_l2norm, l2norm_eps, dot_precision,
        )
    else:
        o, S = fda_triton(
            q, k, v, beta, chunk_seq_length=C, frames_per_group=G, scale=scale,
            g_frame=g_frame, initial_state=initial_state, output_final_state=output_final_state,
            return_states=False, qk_l2norm=qk_l2norm, l2norm_eps=l2norm_eps,
            dot_precision=dot_precision, finish_group=finish_group,
        )
    if pad:
        o = o[:, :T]                       # drop the padded frames' outputs
    return o, (S if output_final_state else None)
