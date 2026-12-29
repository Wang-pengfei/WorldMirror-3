"""Self-contained co-visibility (frustum-overlap) computation for multi-view scenes.

Reusable across ANY dataset whose per-scene frames share ONE world coordinate
frame and carry (depth, intrinsics K, camera-to-world pose). Given N frames it
produces a sparse overlap edge list ``[M, 3]`` with rows ``(i, j, score)`` in the
SAME format the framework's overlap-graph loaders already consume (see
``worldmirror3.datasets.loaders.mp3d_h5`` / ``train.mp3d``): i, j are LOCAL frame
indices (0..N-1) and score in (0, 1] is the pairwise co-visibility.

Algorithm (depth reprojection; cf. MapAnything / the mp3d overlap.npy):
  For an ordered pair (a -> b): back-project frame a's depth into world points,
  project them into frame b, and count the fraction that land inside b's image
  AND whose reprojected z agrees with b's own depth there (``|z - depth_b(u,v)| /
  depth_b < rel_tol``). The depth-consistency test is what distinguishes a truly
  co-visible surface from a camera merely *pointing through* geometry into a
  different room (a pure frustum test would wrongly call those co-visible).
  The undirected score is the symmetric mean ``0.5 * (a->b + b->a)``.

Pixels are subsampled by ``stride`` for speed; O(N^2) pairs, so this is a
one-time offline precompute (graft the result into the H5, then the dataloader
samples from it at train time — no per-fetch cost).

No repo imports: depends only on numpy. Import from a packer/graft script.
"""
import numpy as np


def _backproject(depth, K, stride):
    """Frame pixels -> camera-space points. Returns (pts_cam[P,3], z[P]) for
    valid (depth>0) subsampled pixels. Camera convention: OpenCV (x-right,
    y-down, z-forward), K is the pinhole intrinsic on the depth grid."""
    H, W = depth.shape
    ys, xs = np.mgrid[0:H:stride, 0:W:stride]
    xs = xs.reshape(-1)
    ys = ys.reshape(-1)
    z = depth[ys, xs].astype(np.float64)
    m = z > 0
    if not m.any():
        return np.empty((0, 3)), np.empty((0,))
    xs, ys, z = xs[m], ys[m], z[m]
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    x = (xs - cx) / fx * z
    y = (ys - cy) / fy * z
    return np.stack([x, y, z], axis=1), z


def _covis_directed(pts_world_a, K_b, c2w_b, depth_b, rel_tol):
    """Fraction of frame-a world points that reproject into frame b's image AND
    are depth-consistent with b's own depth. c2w_b is camera-to-world (4x4)."""
    if len(pts_world_a) == 0:
        return 0.0
    R = c2w_b[:3, :3]
    t = c2w_b[:3, 3]
    # world -> camera b:  X_cam = R^T (X_world - t)
    Xc = (pts_world_a - t[None, :]) @ R
    zb = Xc[:, 2]
    front = zb > 1e-3
    if not front.any():
        return 0.0
    fx, fy = K_b[0, 0], K_b[1, 1]
    cx, cy = K_b[0, 2], K_b[1, 2]
    u = fx * Xc[:, 0] / np.clip(zb, 1e-6, None) + cx
    v = fy * Xc[:, 1] / np.clip(zb, 1e-6, None) + cy
    H, W = depth_b.shape
    ui = np.round(u).astype(np.int64)
    vi = np.round(v).astype(np.int64)
    inb = front & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    if not inb.any():
        return 0.0
    ui_c = np.clip(ui, 0, W - 1)
    vi_c = np.clip(vi, 0, H - 1)
    db = depth_b[vi_c, ui_c].astype(np.float64)
    # depth-consistent: b has valid depth there and it matches the reprojected z
    consistent = inb & (db > 0) & (np.abs(zb - db) / np.clip(db, 1e-6, None) < rel_tol)
    # denominator = total valid source points (len of pts), so score is the
    # fraction of frame-a's surface visible in b — matches mp3d's overlap semantics.
    return float(consistent.sum()) / float(len(pts_world_a))


def compute_covis_matrix(depths, Ks, poses_c2w, rel_tol=0.05, min_score=0.01,
                         stride=8, max_points=20000):
    """Compute the sparse symmetric co-visibility edge list for one scene.

    Args:
        depths:    list/array of N depth maps [H, W] (float, 0 = invalid). May
                   have per-frame differing H/W.
        Ks:        list/array of N intrinsics [3, 3] on each depth grid.
        poses_c2w: list/array of N camera-to-world matrices [4, 4] (OpenCV,
                   SHARED world frame across all N frames).
        rel_tol:   relative depth-agreement tolerance for the consistency test.
        min_score: only edges with symmetric score > min_score are kept.
        stride:    pixel subsample step for the source back-projection.
        max_points: cap per-frame source points (random subsample) to bound cost
                    on very high-res frames.

    Returns:
        edges [M, 3] float32, rows (i, j, score), i<j is NOT enforced — BOTH
        directions (i,j) and (j,i) are emitted with the same symmetric score, so
        a loader can do ``overlap[overlap[:,0]==ref]`` to get ref's neighbours
        (exactly the mp3d access pattern).
    """
    N = len(depths)
    rng = np.random.default_rng(0)  # deterministic subsample
    # Pre-backproject every frame into WORLD space once.
    world_pts = []
    for i in range(N):
        pc, _ = _backproject(np.asarray(depths[i]), np.asarray(Ks[i], dtype=np.float64), stride)
        if len(pc) > max_points:
            sel = rng.choice(len(pc), max_points, replace=False)
            pc = pc[sel]
        c2w = np.asarray(poses_c2w[i], dtype=np.float64)
        if len(pc):
            pw = pc @ c2w[:3, :3].T + c2w[:3, 3][None, :]
        else:
            pw = pc
        world_pts.append(pw)

    edges = []
    for i in range(N):
        for j in range(i + 1, N):
            s_ij = _covis_directed(world_pts[i], np.asarray(Ks[j], dtype=np.float64),
                                   np.asarray(poses_c2w[j], dtype=np.float64),
                                   np.asarray(depths[j]), rel_tol)
            s_ji = _covis_directed(world_pts[j], np.asarray(Ks[i], dtype=np.float64),
                                   np.asarray(poses_c2w[i], dtype=np.float64),
                                   np.asarray(depths[i]), rel_tol)
            score = 0.5 * (s_ij + s_ji)
            if score > min_score:
                edges.append((i, j, score))
                edges.append((j, i, score))
    if not edges:
        return np.empty((0, 3), dtype=np.float32)
    return np.asarray(edges, dtype=np.float32)


def neighbor_stats(edges, N, thresholds=(0.05, 0.1, 0.15)):
    """Quick diagnostics: per-frame neighbour-count distribution at thresholds.
    Returns dict{thr: dict(mean, median, min, frac_ge)}. frac_ge is keyed later
    by the caller. Used to sanity-check a scene can support a given num_views."""
    out = {}
    for thr in thresholds:
        cnt = np.zeros(N, dtype=np.int64)
        if len(edges):
            m = edges[:, 2] > thr
            src = edges[m, 0].astype(np.int64)
            np.add.at(cnt, src, 1)
        out[thr] = dict(mean=float(cnt.mean()), median=float(np.median(cnt)),
                        min=int(cnt.min()) if N else 0)
    return out
