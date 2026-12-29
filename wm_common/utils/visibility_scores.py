"""Per-point visibility votes against reference views.

Camera and depth confidence are not used. Depth and color are sampled with
manual bilinear interpolation in float64 with explicit evaluation order and FMA
disabled, so results are reproducible.
"""
import time
import numpy as np
import torch
import triton
import triton.language as tl

VOTE_KEYS = ['observed', 'support', 'support05', 'free', 'verified_free',
             'behind_color', 'behind_far', 'support_groups', 'free_groups']


@triton.jit
def _visibility_vote_kernel(points_ptr, depth_ptr, mask_ptr, image_ptr, c2w_ptr, intr_ptr, color_ptr,
                            frames_ptr, trusted_ptr, out_ptr,
                            N: tl.constexpr, H: tl.constexpr, W: tl.constexpr, F: tl.constexpr,
                            BLOCK: tl.constexpr, TAU: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_range = offs < N
    px = tl.load(points_ptr + offs * 3, in_range, 0).to(tl.float64)
    py = tl.load(points_ptr + offs * 3 + 1, in_range, 0).to(tl.float64)
    pz = tl.load(points_ptr + offs * 3 + 2, in_range, 0).to(tl.float64)
    cr = tl.load(color_ptr + offs * 3, in_range, 0).to(tl.float64) / 255.
    cg = tl.load(color_ptr + offs * 3 + 1, in_range, 0).to(tl.float64) / 255.
    cb = tl.load(color_ptr + offs * 3 + 2, in_range, 0).to(tl.float64) / 255.
    observed = tl.full((BLOCK,), 0, tl.int32)
    support = observed
    support05 = observed
    free = observed
    verified_free = observed
    behind_color = observed
    behind_far = observed
    support_groups = observed
    free_groups = observed
    group_support = tl.full((BLOCK,), False, tl.int1)
    group_free = group_support
    for j in range(F):
        frame = tl.load(frames_ptr + j)
        x = px - tl.load(c2w_ptr + frame * 16 + 3).to(tl.float64)
        y = py - tl.load(c2w_ptr + frame * 16 + 7).to(tl.float64)
        z = pz - tl.load(c2w_ptr + frame * 16 + 11).to(tl.float64)
        cx = (x * tl.load(c2w_ptr + frame * 16).to(tl.float64) + y * tl.load(c2w_ptr + frame *
              16 + 4).to(tl.float64)) + z * tl.load(c2w_ptr + frame * 16 + 8).to(tl.float64)
        cy = (x * tl.load(c2w_ptr + frame * 16 + 1).to(tl.float64) + y * tl.load(c2w_ptr + frame *
              16 + 5).to(tl.float64)) + z * tl.load(c2w_ptr + frame * 16 + 9).to(tl.float64)
        cz = (x * tl.load(c2w_ptr + frame * 16 + 2).to(tl.float64) + y * tl.load(c2w_ptr + frame *
              16 + 6).to(tl.float64)) + z * tl.load(c2w_ptr + frame * 16 + 10).to(tl.float64)
        u = (tl.load(intr_ptr + frame * 9).to(tl.float64) * cx) / \
            tl.maximum(cz, 1e-8) + tl.load(intr_ptr + frame * 9 + 2).to(tl.float64)
        v = (tl.load(intr_ptr + frame * 9 + 4).to(tl.float64) * cy) / \
            tl.maximum(cz, 1e-8) + tl.load(intr_ptr + frame * 9 + 5).to(tl.float64)
        inside = in_range & (cz > .02) & (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
        # Behind-camera projections can overflow int32 before the masked loads.
        u = tl.where(inside, u, 0.)
        v = tl.where(inside, v, 0.)
        xx = tl.floor(u).to(tl.int32)
        yy = tl.floor(v).to(tl.int32)
        a = u - xx
        b = v - yy
        base = frame * H * W + yy * W + xx
        d00 = tl.load(depth_ptr + base, inside, 0).to(tl.float64)
        d01 = tl.load(depth_ptr + base + 1, inside, 0).to(tl.float64)
        d10 = tl.load(depth_ptr + base + W, inside, 0).to(tl.float64)
        d11 = tl.load(depth_ptr + base + W + 1, inside, 0).to(tl.float64)
        m00 = tl.load(mask_ptr + base, inside, 0)
        m01 = tl.load(mask_ptr + base + 1, inside, 0)
        m10 = tl.load(mask_ptr + base + W, inside, 0)
        m11 = tl.load(mask_ptr + base + W + 1, inside, 0)
        ref = (d00 * (1 - a) + d01 * a) * (1 - b) + (d10 * (1 - a) + d11 * a) * b
        valid = inside & m00 & m01 & m10 & m11 & (ref > 0) & (ref < float('inf'))
        delta = (ref - cz) / tl.maximum(tl.maximum(ref, cz), 1e-8)
        is_support = valid & (tl.abs(delta) <= TAU)
        is_free = valid & (delta > TAU)
        trusted = tl.load(trusted_ptr + base, inside, 0) & tl.load(trusted_ptr + base + 1, inside,
                                                                   0) & tl.load(trusted_ptr + base + W, inside, 0) & tl.load(trusted_ptr + base + W + 1, inside, 0)
        observed += valid
        support += is_support
        support05 += valid & (tl.abs(delta) <= .05)
        free += is_free
        verified_free += is_free & trusted
        color_error = tl.full((BLOCK,), 0., tl.float64)
        for channel in tl.static_range(3):
            q00 = tl.load(image_ptr + base * 3 + channel, inside, 0).to(tl.float64)
            q01 = tl.load(image_ptr + (base + 1) * 3 + channel, inside, 0).to(tl.float64)
            q10 = tl.load(image_ptr + (base + W) * 3 + channel, inside, 0).to(tl.float64)
            q11 = tl.load(image_ptr + (base + W + 1) * 3 + channel, inside, 0).to(tl.float64)
            q = ((q00 * (1 - a) + q01 * a) * (1 - b) + (q10 * (1 - a) + q11 * a) * b) / 255.
            point_channel = cr if channel == 0 else (cg if channel == 1 else cb)
            color_error += tl.abs(q - point_channel)
        behind_color += valid & (delta < -.03) & (delta > -.12) & (color_error < .36)
        behind_far += valid & (delta <= -.12)
        group_support |= is_support
        group_free |= is_free
        # Fixed blocks of 8 temporal reference views avoid rewarding highly
        # correlated votes as if they were independent wide-baseline evidence.
        if (j + 1) % 8 == 0 or j == F - 1:
            support_groups += group_support
            free_groups += group_free
            group_support = tl.full((BLOCK,), False, tl.int1)
            group_free = group_support
    for key in tl.static_range(9):
        value = observed if key == 0 else (support if key == 1 else (support05 if key == 2 else (free if key == 3 else (
            verified_free if key == 4 else (behind_color if key == 5 else (behind_far if key == 6 else (support_groups if key == 7 else free_groups)))))))
        tl.store(out_ptr + key * N + offs, value, in_range)


def _to_device(array, device):
    # The kernel uses flat row-major offsets, not tensor strides. In particular,
    # linalg.inv returns column-major cameras and permute gives strided HWC RGB.
    return torch.from_numpy(np.array(array, copy=True, order='C')).to(device)


def _upload_inputs(points, colors, raw, keep, frames, device='cuda:0'):
    return [_to_device(points, device), _to_device(raw['depth'], device), _to_device(keep, device),
            _to_device(raw['rgb'], device), _to_device(raw['c2w'], device), _to_device(raw['K'], device),
            _to_device(colors, device), _to_device(np.asarray(frames, np.int32), device)]


def compute_visibility_votes(points, colors, raw, keep, frames, device='cuda:0', tolerance=.03, trusted=None):
    """Count visibility votes for every point against the reference ``frames``.

    Returns:
        ``(votes, timings)`` where ``votes`` maps each name in ``VOTE_KEYS`` to an
        (N,) int16 array.
    """
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    inputs = _upload_inputs(points, colors, raw, keep, frames, device)
    trusted_gpu = _to_device(keep if trusted is None else trusted, device)
    n = len(points)
    _, h, w = raw['depth'].shape
    output = torch.empty((len(VOTE_KEYS), n), device=device, dtype=torch.int16)
    torch.cuda.synchronize(device)
    uploaded = time.perf_counter()
    _visibility_vote_kernel[(triton.cdiv(n, 256),)](*inputs, trusted_gpu, output, n, h,
                                                    w, len(frames), 256, tolerance, enable_fp_fusion=False)
    torch.cuda.synchronize(device)
    computed = time.perf_counter()
    votes = output.cpu().numpy()
    torch.cuda.synchronize(device)
    return dict(zip(VOTE_KEYS, votes)), {'total_seconds': time.perf_counter() - start,
                                         'upload_seconds': uploaded - start, 'kernel_seconds': computed - uploaded,
                                         'download_seconds': time.perf_counter() - computed, 'reference_count': len(frames),
                                         'precision': 'float64, explicit arithmetic, FMA disabled', 'includes_compile_if_cold': True}
