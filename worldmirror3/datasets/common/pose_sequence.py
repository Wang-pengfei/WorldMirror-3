import os
import numpy as np
from collections import defaultdict

from worldmirror3.datasets.common.debug_print import debug_verbose


def _backproject_depth(
    depthmap: np.ndarray,
    intrinsics: np.ndarray,
    pose: np.ndarray,
    subsample: int = 8,
    depth_percentile: float = 99.0,
) -> np.ndarray:
    """Back-project a sub-sampled depth map into world-space point cloud.

    Parameters
    ----------
    depthmap : np.ndarray, shape (H, W)
    intrinsics : np.ndarray, shape (3, 3)
    pose : np.ndarray, shape (4, 4)  camera-to-world
    subsample : int
    depth_percentile : float

    Returns
    -------
    pts_world : np.ndarray, shape (M, 3), or empty array if no valid pixels.
    """
    H, W = depthmap.shape
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]

    ys = np.arange(0, H, subsample)
    xs = np.arange(0, W, subsample)
    xv, yv = np.meshgrid(xs, ys)
    xv = xv.ravel().astype(np.float32)
    yv = yv.ravel().astype(np.float32)
    d  = depthmap[yv.astype(int), xv.astype(int)].astype(np.float32)

    valid = np.isfinite(d) & (d > 0.0)
    if valid.sum() == 0:
        return np.empty((0, 3), dtype=np.float32)

    d, xv, yv = d[valid], xv[valid], yv[valid]
    d_max = float(np.percentile(d, depth_percentile))
    mask = d <= d_max
    if mask.sum() == 0:
        return np.empty((0, 3), dtype=np.float32)
    d, xv, yv = d[mask], xv[mask], yv[mask]

    Xc = (xv - cx) * d / fx
    Yc = (yv - cy) * d / fy
    pts_cam = np.stack([Xc, Yc, d, np.ones_like(d)], axis=1)  # (M, 4)
    pts_world = (pose @ pts_cam.T).T[:, :3]                    # (M, 3)
    return pts_world.astype(np.float32)


def _recall_pts_in_view(
    pts_world: np.ndarray,
    depthmap_tgt: np.ndarray,
    intrinsics_tgt: np.ndarray,
    pose_tgt: np.ndarray,
    depth_tol: float = 0.1,
) -> float:
    """Compute the fraction of world-space points visible in a target view.

    A source point is considered **visible** in the target view when:

    1. It projects to a pixel inside the target image bounds.
    2. Its projected depth is within ``depth_tol`` (relative) of the
       target depth map value at that pixel::

           |z_proj - d_tgt| / d_tgt <= depth_tol

    Parameters
    ----------
    pts_world : np.ndarray, shape (M, 3)
        World-space 3-D points sampled from the source view.
    depthmap_tgt : np.ndarray, shape (H, W)
        Depth map of the target view.
    intrinsics_tgt : np.ndarray, shape (3, 3)
    pose_tgt : np.ndarray, shape (4, 4)  camera-to-world of target view
    depth_tol : float
        Relative depth tolerance for the visibility check.  Default 0.1
        (10 %).

    Returns
    -------
    tuple[int, int]
        ``(consistent_count, total_pts)`` where ``total_pts`` is the number
        of input points and ``consistent_count`` is how many of them are
        visible in the target view.  Returns ``(0, 0)`` if ``pts_world`` is
        empty.
    """
    if len(pts_world) == 0:
        return (0, 0)

    H, W = depthmap_tgt.shape
    fx, fy = intrinsics_tgt[0, 0], intrinsics_tgt[1, 1]
    cx, cy = intrinsics_tgt[0, 2], intrinsics_tgt[1, 2]

    # Transform world points into target camera space
    pose_inv = np.linalg.inv(pose_tgt)                          # world-to-cam
    ones = np.ones((len(pts_world), 1), dtype=np.float32)
    pts_h = np.concatenate([pts_world, ones], axis=1)           # (M, 4)
    pts_cam = (pose_inv @ pts_h.T).T[:, :3]                     # (M, 3)

    # Keep only points in front of the camera
    z = pts_cam[:, 2]
    front = z > 0.0
    if front.sum() == 0:
        return (0, len(pts_world))
    pts_cam = pts_cam[front]
    z = z[front]

    # Project to pixel coordinates
    u = pts_cam[:, 0] * fx / z + cx
    v = pts_cam[:, 1] * fy / z + cy

    # Check image bounds
    ui = np.round(u).astype(int)
    vi = np.round(v).astype(int)
    in_bounds = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    if in_bounds.sum() == 0:
        return (0, len(pts_world))

    ui, vi, z = ui[in_bounds], vi[in_bounds], z[in_bounds]

    # Depth consistency check
    d_tgt = depthmap_tgt[vi, ui].astype(np.float32)
    valid_tgt = np.isfinite(d_tgt) & (d_tgt > 0.0)
    if valid_tgt.sum() == 0:
        return (0, len(pts_world))

    z_proj  = z[valid_tgt]
    d_tgt   = d_tgt[valid_tgt]
    consistent = np.abs(z_proj - d_tgt) / (d_tgt + 1e-6) <= depth_tol

    return (int(consistent.sum()), len(pts_world))


def compute_covisibility_score(
    depthmap_a: np.ndarray,
    intrinsics_a: np.ndarray,
    pose_a: np.ndarray,
    depthmap_b: np.ndarray,
    intrinsics_b: np.ndarray,
    pose_b: np.ndarray,
    subsample: int = 8,
    depth_percentile: float = 99.0,
    depth_tol: float = 0.1,
) -> float:
    """Estimate the covisibility between two views via mutual point-projection recall.

    Algorithm
    ---------
    1. Back-project view A's depth map into world-space points ``P_A``.
    2. Back-project view B's depth map into world-space points ``P_B``.
    3. Compute ``recall(A→B)``: fraction of ``P_A`` that projects into view B
       with consistent depth.
    4. Compute ``recall(B→A)``: fraction of ``P_B`` that projects into view A
       with consistent depth.
    5. Return ``recall(A→B) × recall(B→A)`` as a symmetric covisibility score
       in [0, 1].

    This is more accurate than 3D AABB IoU because it accounts for occlusion
    and perspective differences between views.

    Parameters
    ----------
    depthmap_a, depthmap_b : np.ndarray, shape (H, W)
    intrinsics_a, intrinsics_b : np.ndarray, shape (3, 3)
    pose_a, pose_b : np.ndarray, shape (4, 4)  camera-to-world
    subsample : int
        Sub-sampling stride for depth back-projection.
    depth_percentile : float
        Upper depth percentile for outlier clipping.
    depth_tol : float
        Relative depth tolerance for the visibility check (default 0.1).

    Returns
    -------
    float
        Covisibility score in [0, 1].
    """
    pts_a = _backproject_depth(depthmap_a, intrinsics_a, pose_a,
                               subsample=subsample,
                               depth_percentile=depth_percentile)
    pts_b = _backproject_depth(depthmap_b, intrinsics_b, pose_b,
                               subsample=subsample,
                               depth_percentile=depth_percentile)

    consistent_ab, num_a = _recall_pts_in_view(
        pts_a, depthmap_b, intrinsics_b, pose_b, depth_tol=depth_tol)
    consistent_ba, num_b = _recall_pts_in_view(
        pts_b, depthmap_a, intrinsics_a, pose_a, depth_tol=depth_tol)

    total = num_a + num_b
    if total == 0:
        return 0.0
    # return float(consistent_ab + consistent_ba) / float(total)
    return np.sqrt(consistent_ab / num_a * consistent_ba / num_b)


def build_covisibility_graph(
    poses: list,
    depthmaps: list,
    intrinsics: list,
    iou_threshold: float = 0.0,
    subsample: int = 8,
    depth_percentile: float = 99.0,
    depth_tol: float = 0.1,
    keep_below_threshold: bool = False,
    dist_weight_alpha: float = 0.0,
) -> np.ndarray:
    """Build a covisibility graph weighted by *inverse* mutual-projection recall.

    For each pair of views, the covisibility score is computed by
    :func:`compute_covisibility_score` (mutual point-projection recall
    product).  The edge weight is defined as::

        w(i, j) = 1 - adjusted_score(i, j)

    where ``adjusted_score`` is optionally modulated by camera translation
    distance (see ``dist_weight_alpha``).

    All N×N pairs are always evaluated (no K-NN positional pre-filter).

    * **MST mode** (``keep_below_threshold=False``, default): edges with
      covisibility score strictly below ``iou_threshold`` are set to ``inf``
      (hard disconnect).  This guarantees that every edge in the resulting
      graph — and therefore every adjacent pair in the DFS traversal — meets
      the minimum overlap requirement.

    * **Greedy-NN mode** (``keep_below_threshold=True``): all edges are kept
      with their true weight (score=0 → weight=1.0) so the graph stays fully
      connected and the greedy traversal can always proceed.

    Distance modulation (``dist_weight_alpha > 0``)
    -----------------------------------------------
    When ``dist_weight_alpha > 0``, the raw covisibility score is multiplied
    by a distance-based decay factor before being used as the edge weight::

        translations = [pose[:3, 3] for pose in poses]
        dist_norm(i, j) = ||t_i - t_j|| / median_pairwise_dist
        penalty(i, j)   = exp(-dist_weight_alpha * dist_norm(i, j))
        adjusted_score  = covisibility_score * penalty
        w(i, j)         = 1 - adjusted_score

    This means that, for equal covisibility, closer cameras get a smaller
    (better) edge weight and are therefore preferred by MST / greedy-NN.
    The median pairwise distance is used as the normalisation scale so the
    effect is scene-scale invariant.  Setting ``dist_weight_alpha=0`` (the
    default) disables the modulation entirely.

    Parameters
    ----------
    poses : list of np.ndarray, each shape (4, 4)
    depthmaps : list of np.ndarray, each shape (H, W)
    intrinsics : list of np.ndarray, each shape (3, 3)
    iou_threshold : float
        Minimum covisibility score for an edge to be kept in MST mode.
        Edges strictly below this value are set to ``inf``.  Default 0.0
        keeps all edges.
    subsample : int
        Pixel sub-sampling stride passed to :func:`compute_covisibility_score`.
    depth_percentile : float
        Depth outlier clipping percentile passed to
        :func:`compute_covisibility_score`.
    depth_tol : float
        Relative depth tolerance for the visibility check, passed to
        :func:`compute_covisibility_score`.  Default 0.1.
    keep_below_threshold : bool
        If True, edges below ``iou_threshold`` are kept (weight clamped to
        1.0) instead of being set to ``inf``.  Use this for greedy-NN mode
        where full connectivity is required.  Default False.
    dist_weight_alpha : float
        Exponential decay coefficient for the distance-based score penalty.
        ``0.0`` (default) disables distance modulation.  Larger values give
        stronger preference to nearby cameras (e.g. ``1.0`` halves the score
        at ``dist_norm = ln(2) ≈ 0.69`` median distances away).

    Returns
    -------
    np.ndarray, shape (N, N)  (dtype float32, may contain inf)
    """
    n = len(poses)
    INF = float("inf")

    dist = np.full((n, n), INF, dtype=np.float32)
    np.fill_diagonal(dist, 0.0)

    # --- pre-compute distance modulation factors (scene-scale invariant) ---
    use_dist_modulation = dist_weight_alpha > 0.0
    if use_dist_modulation:
        translations = np.array([p[:3, 3] for p in poses], dtype=np.float64)  # (N, 3)
        # Compute all pairwise distances for median normalisation
        pairwise_dists = []
        for i in range(n):
            for j in range(i + 1, n):
                pairwise_dists.append(np.linalg.norm(translations[i] - translations[j]))
        median_dist = float(np.median(pairwise_dists)) if pairwise_dists else 1.0
        if median_dist < 1e-8:
            median_dist = 1.0  # degenerate scene: all cameras at same position

    for i in range(n):
        for j in range(i + 1, n):
            score = compute_covisibility_score(
                depthmaps[i], intrinsics[i], poses[i],
                depthmaps[j], intrinsics[j], poses[j],
                subsample=subsample,
                depth_percentile=depth_percentile,
                depth_tol=depth_tol,
            )

            # --- optional distance modulation ---
            if use_dist_modulation:
                cam_dist = float(np.linalg.norm(translations[i] - translations[j]))
                dist_norm = cam_dist / median_dist
                penalty = float(np.exp(-dist_weight_alpha * dist_norm))
                score = score * penalty

            if score < iou_threshold:
                if keep_below_threshold:
                    # Greedy mode: keep edge but clamp weight to max distance
                    w = np.float32(1.0)
                else:
                    # MST mode: hard disconnect — leave as inf
                    continue
            else:
                w = np.float32(1.0 - score)
            dist[i, j] = w
            dist[j, i] = w

    return dist




def sort_poses_by_greedy_nn(dist: np.ndarray, start: int = 0) -> list:
    """Sort views greedily by always visiting the nearest unvisited neighbour.

    Starting from ``start``, at each step the unvisited node with the
    **smallest edge weight** to the current node is chosen next.  If no
    finite-weight neighbour remains, the traversal stops (disconnected nodes
    are silently dropped).

    Parameters
    ----------
    dist : np.ndarray, shape (N, N)
        Pairwise distance / weight matrix (may contain ``inf`` for
        disconnected pairs).  Diagonal should be 0.
    start : int
        Index of the starting node.

    Returns
    -------
    list of int
        Visit order (may be shorter than N if the graph is disconnected).
    """
    n = dist.shape[0]
    visited = [False] * n
    order = []

    current = start
    visited[current] = True
    order.append(current)

    for _ in range(n - 1):
        row = dist[current].copy()
        row[visited] = float("inf")          # mask already-visited nodes
        best = int(np.argmin(row))
        if not np.isfinite(row[best]):
            break                             # no reachable neighbour left
        visited[best] = True
        order.append(best)
        current = best

    print(f"After greedy nn, {len(order)} views remain")
    return order


def sort_poses_by_mst(poses: list,
                      depthmaps: list,
                      intrinsics: list,
                      start: int = 0,
                      iou_threshold: float = 0.0,
                      depth_subsample: int = 8,
                      depth_percentile: float = 99.0,
                      depth_tol: float = 0.1,
                      method: str = "mst",
                      dist_weight_alpha: float = 0.0) -> list:
    """Sort camera poses into a smooth sequence via covisibility graph + MST/greedy-NN + DFS.

    Algorithm
    ---------
    An all-pairs covisibility graph is built: each view's depth map is
    back-projected into world-space points and mutual projection recall is
    computed for every pair.  Edge weight = ``1 - adjusted_score``, so
    views with high overlap (and optionally close distance) get small weights.

    In **MST mode**, edges with covisibility score strictly below
    ``iou_threshold`` are hard-disconnected (set to ``inf``), guaranteeing
    that every adjacent pair in the final sequence meets the minimum overlap
    requirement.

    Then one of two traversal strategies is applied (controlled by
    ``method``):

    * ``"mst"`` *(default)* — global optimum via **Prim's MST + DFS**:
      builds the minimum spanning tree of the covisibility graph, then
      performs a DFS starting from ``start``, always visiting the
      lighter-edge child first.  Produces a globally smooth ordering.

    * ``"greedy"`` — **greedy nearest-neighbour**: starting from ``start``,
      repeatedly moves to the unvisited node with the smallest edge weight
      to the current node.  Faster but locally greedy.

    In both modes, disconnected nodes are **silently dropped**: the returned
    list may be shorter than ``len(poses)``.

    Parameters
    ----------
    poses : list of np.ndarray, each shape (4, 4)
        Camera-to-world matrices for the candidate views.
    depthmaps : list of np.ndarray, each shape (H, W)
        Per-view depth maps used for covisibility computation.
    intrinsics : list of np.ndarray, each shape (3, 3)
        Per-view camera intrinsic matrices.
    start : int
        Index of the pose to begin the traversal from (default 0).
    iou_threshold : float
        Minimum covisibility score for an edge to be kept (MST mode only).
        Edges strictly below this value are hard-disconnected (set to ``inf``).
        set to ``inf``.  Default 0.0.
    depth_subsample : int
        Pixel sub-sampling stride for depth back-projection.  Larger values
        are faster but less accurate.  Default 8.
    depth_percentile : float
        Upper depth percentile used to clip outliers before back-projection.
        Default 99.0.
    depth_tol : float
        Relative depth tolerance for the point-projection visibility check.
        Default 0.1 (10 %).
    method : str
        Traversal strategy: ``"mst"`` (Prim's MST + DFS, global optimum) or
        ``"greedy"`` (greedy nearest-neighbour).  Default ``"mst"``.
    dist_weight_alpha : float
        Exponential decay coefficient for distance-based score modulation.
        ``0.0`` (default) disables it.  Passed through to
        :func:`build_covisibility_graph`.  See that function for details.

    Returns
    -------
    list of int
        Indices into ``poses`` in a smooth traversal order.
    """
    n = len(poses)
    if n <= 1:
        return list(range(n))

    if method == "greedy":
        # Full all-pairs graph: no IoU threshold hard-disconnect
        dist = build_covisibility_graph(
            poses, depthmaps, intrinsics,
            iou_threshold=iou_threshold,
            subsample=depth_subsample,
            depth_percentile=depth_percentile,
            depth_tol=depth_tol,
            keep_below_threshold=True,
            dist_weight_alpha=dist_weight_alpha,
        )
        return sort_poses_by_greedy_nn(dist, start=start)

    # method == "mst": all-pairs graph with hard IoU threshold disconnect
    dist = build_covisibility_graph(
        poses, depthmaps, intrinsics,
        iou_threshold=iou_threshold,
        subsample=depth_subsample,
        depth_percentile=depth_percentile,
        depth_tol=depth_tol,
        keep_below_threshold=False,
        dist_weight_alpha=dist_weight_alpha,
    )

    # ------------------------------------------------------------------
    # method == "mst": Prim's MST + DFS    #   key[i]    = cheapest edge weight connecting i to the current tree
    #   parent[i] = which tree node i is attached to
    # ------------------------------------------------------------------
    INF = float("inf")
    key = [INF] * n
    parent = [-1] * n
    in_mst = [False] * n

    key[start] = 0.0

    for _ in range(n):
        # Pick the unvisited node with the smallest key (O(n) scan — fine for
        # typical scene sizes of a few dozen to a few hundred frames)
        u = -1
        min_key = INF
        for v in range(n):
            if not in_mst[v] and key[v] < min_key:
                min_key = key[v]
                u = v

        if u == -1:
            # Remaining nodes are all disconnected (inf edges only).
            # Strictly drop them — do not force-connect.
            break

        in_mst[u] = True

        # Relax neighbours
        for v in range(n):
            if not in_mst[v] and dist[u, v] < key[v]:
                key[v] = dist[u, v]
                parent[v] = u

    # ------------------------------------------------------------------
    # Step 2: Build adjacency list from MST edges, pruning low-quality
    #         bridge edges, then extract the connected component of `start`
    # ------------------------------------------------------------------
    # weight threshold: edges with score < iou_threshold have w > w_thresh
    w_thresh = 1.0 - iou_threshold

    mst_adj = defaultdict(list)  # node -> [(edge_weight, neighbour), ...]
    for v in range(n):
        if parent[v] != -1:
            w = float(dist[parent[v], v])
            # Drop inf edges (hard-disconnected) AND edges below the
            # covisibility threshold (w > w_thresh means score < iou_threshold).
            # This prevents low-quality "bridge" edges from linking otherwise
            # well-connected sub-clusters and causing score=0 jumps in the
            # final sequence.
            if not np.isfinite(w) or w > w_thresh:
                continue
            mst_adj[parent[v]].append((w, v))
            mst_adj[v].append((w, parent[v]))

    # Keep only the connected component that contains `start`.
    # Any sub-cluster reachable only via a pruned bridge edge is dropped.
    reachable: set[int] = set()
    bfs_queue = [start]
    while bfs_queue:
        cur = bfs_queue.pop()
        if cur in reachable:
            continue
        reachable.add(cur)
        for _, nb in mst_adj[cur]:
            if nb not in reachable:
                bfs_queue.append(nb)

    # Remove nodes not in the reachable set from mst_adj
    for node in list(mst_adj.keys()):
        if node not in reachable:
            del mst_adj[node]
        else:
            mst_adj[node] = [(w, nb) for w, nb in mst_adj[node] if nb in reachable]

    mst_nodes = sorted(reachable)

    # ------------------------------------------------------------------
    # Step 3: Build initial tour via MST Euler-tour shortcutting
    #
    # Perform a pre-order DFS on the MST (visiting lighter edges first),
    # recording the full Euler tour (with backtrack revisits), then
    # shortcut to the first-occurrence sequence.  This gives a valid
    # Hamiltonian path over mst_nodes as the starting point for 2-opt.
    # ------------------------------------------------------------------
    for node in mst_adj:
        mst_adj[node].sort(key=lambda x: x[0])  # sort by weight ascending

    euler_tour: list[int] = []
    visited_dfs = [False] * n
    # Stack entries: (node_to_visit, backtrack_to)
    stack = [(start, -1)]
    while stack:
        node, backtrack_to = stack.pop()
        if visited_dfs[node]:
            euler_tour.append(node)
            continue
        visited_dfs[node] = True
        euler_tour.append(node)
        if backtrack_to != -1:
            stack.append((backtrack_to, -1))
        # Push children heaviest-first so lightest is popped first (LIFO)
        children = [(w, nb) for w, nb in mst_adj[node] if not visited_dfs[nb]]
        children.sort(key=lambda x: x[0], reverse=True)
        for _, nb in children:
            stack.append((nb, node))

    # Shortcut: keep first occurrence only
    seen: set[int] = set()
    route: list[int] = []
    for node in euler_tour:
        if node not in seen:
            seen.add(node)
            route.append(node)

    # ------------------------------------------------------------------
    # Step 4: 2-opt improvement on the open path (TSP path, not cycle)
    #
    # Cost function
    # -------------
    # We use the raw pairwise distance matrix `dist` (which already encodes
    # the covisibility threshold via inf values).  To allow 2-opt to
    # *skip* nodes that would require crossing an inf edge, we replace inf
    # with a large-but-finite penalty:
    #
    #   edge_cost(i, j) = dist[i, j]   if finite
    #                   = PENALTY       otherwise
    #
    # where PENALTY >> 1.0 (the maximum finite edge weight).  This lets
    # 2-opt prefer any finite-edge path over an inf-edge path, while still
    # being able to compare alternatives numerically.
    #
    # After 2-opt converges, we do a final **pruning pass**: any node whose
    # both adjacent edges in the final route have cost >= PENALTY is removed
    # from the route (it contributes only bad transitions and is better
    # dropped entirely).
    #
    # Complexity: O(k * m^2) where m = len(route), k = max_iterations.
    # For typical scene sizes (m ~ 20-200) this is fast enough.
    # ------------------------------------------------------------------
    PENALTY = float(n * 2)   # >> 1.0, scales with scene size

    def _edge_cost(a: int, b: int) -> float:
        w = float(dist[a, b])
        return w if np.isfinite(w) else PENALTY

    def _route_cost(r: list[int]) -> float:
        return sum(_edge_cost(r[i], r[i + 1]) for i in range(len(r) - 1))

    # 2-opt for open path: reverse the sub-segment r[i+1 .. j] (inclusive)
    improved = True
    max_iter = 100
    iter_count = 0
    while improved and iter_count < max_iter:
        improved = False
        iter_count += 1
        m = len(route)
        for i in range(m - 2):
            for j in range(i + 2, m):
                # Current cost of edges (i, i+1) and (j-1, j) [if j < m-1]
                # After reversal: edges become (i, j) and (i+1, j+1) [if j < m-1]
                old = _edge_cost(route[i], route[i + 1])
                new = _edge_cost(route[i], route[j])
                if j + 1 < m:
                    old += _edge_cost(route[j], route[j + 1])
                    new += _edge_cost(route[i + 1], route[j + 1])
                if new < old - 1e-9:
                    route[i + 1: j + 1] = route[i + 1: j + 1][::-1]
                    improved = True

    # ------------------------------------------------------------------
    # Step 5: Prune nodes that are only reachable via inf edges
    #
    # After 2-opt, scan the route and remove any node v at position k where
    # BOTH neighbours (route[k-1] and route[k+1]) have dist == inf to v.
    # Such a node contributes two penalty edges and is better dropped.
    # Repeat until no more nodes can be pruned.
    # ------------------------------------------------------------------
    pruned = True
    while pruned:
        pruned = False
        new_route: list[int] = []
        m = len(route)
        for k, v in enumerate(route):
            left_bad  = (k == 0)       or (not np.isfinite(dist[route[k - 1], v]))
            right_bad = (k == m - 1)   or (not np.isfinite(dist[v, route[k + 1]]))
            # Keep the node if at least one neighbour edge is finite,
            # OR if it is the only node left.
            if (left_bad and right_bad) and m > 1:
                pruned = True   # drop this node
            else:
                new_route.append(v)
        route = new_route

    # ------------------------------------------------------------------
    # Step 6: Post-processing — split on sub-threshold transitions and
    #         keep the longest contiguous sub-sequence.
    #
    # Even after 2-opt + pruning, a small number of adjacent pairs may
    # still have covisibility below `iou_threshold` (e.g. because the
    # 2-opt swap that introduced them improved the global cost, or because
    # the only path between two clusters passes through a weak edge).
    # Rather than tolerating these bad transitions, we:
    #   1. Scan every adjacent pair in `route`.
    #   2. Split the route at any pair whose covisibility score is strictly
    #      below `iou_threshold` (i.e. dist[a, b] > w_thresh, or inf).
    #   3. Return the longest resulting sub-sequence.
    #
    # This guarantees that every adjacent pair in the returned sequence
    # satisfies the covisibility requirement.
    # ------------------------------------------------------------------
    segments: list[list[int]] = []
    current_seg: list[int] = [route[0]] if route else []
    for k in range(1, len(route)):
        a, b = route[k - 1], route[k]
        edge_w = float(dist[a, b])
        # dist encodes covisibility as w = 1 - score; threshold is w_thresh = 1 - iou_threshold.
        # A pair is "bad" if score < iou_threshold  ⟺  w > w_thresh  or  w == inf.
        if np.isfinite(edge_w) and edge_w <= w_thresh + 1e-6:
            current_seg.append(b)
        else:
            segments.append(current_seg)
            current_seg = [b]
    if current_seg:
        segments.append(current_seg)

    if segments:
        longest = max(segments, key=len)
    else:
        longest = []

    n_dropped_split = len(route) - len(longest)
    print(f"After MST + 2-opt + split, {len(longest)} views remain "
          f"(2-opt dropped {len(mst_nodes) - len(route)}, "
          f"split dropped {n_dropped_split} across {len(segments)} segment(s), "
          f"2-opt iters={iter_count})")
    return longest


def debug_visualize_covisibility(
    poses: list,
    depthmaps: list,
    intrinsics: list,
    rgb_images: list,
    sorted_order: list,
    out_dir: str,
    subsample: int = 8,
    depth_percentile: float = 99.0,
    depth_tol: float = 0.1,
    max_pairs: int = None,
) -> None:
    """Visualize point-cloud projection between consecutive frames in a sorted sequence.

    For each adjacent pair ``(order[i], order[i+1])`` in the sorted sequence,
    a side-by-side debug image is saved showing:

    * **Top row**: RGB of frame A (left) and frame B (right).
    * **Bottom-left**: Frame B's RGB with frame A's point cloud projected onto
      it.  Pixels are coloured **green** if the projected depth is consistent
      with frame B's depth map (visible / co-visible), **red** otherwise
      (occluded or out-of-bounds).
    * **Bottom-right**: Frame A's RGB with frame B's point cloud projected onto
      it (symmetric check).
    * A text overlay shows the covisibility score for the pair.

    Additionally, a ``summary.png`` is saved with a bar chart of per-pair
    covisibility scores, making it easy to spot problematic transitions.

    Parameters
    ----------
    poses : list of np.ndarray, each shape (4, 4)
    depthmaps : list of np.ndarray, each shape (H, W)
    intrinsics : list of np.ndarray, each shape (3, 3)
    rgb_images : list of np.ndarray, each shape (H, W, 3)  uint8 BGR or RGB
    sorted_order : list of int
        The sorted index sequence returned by :func:`sort_poses_by_mst`.
    out_dir : str
        Directory where debug images are saved.  Created if it does not exist.
    subsample : int
        Sub-sampling stride for depth back-projection.
    depth_percentile : float
        Upper depth percentile for outlier clipping.
    depth_tol : float
        Relative depth tolerance for the visibility check.
    max_pairs : int or None
        If set, only the first ``max_pairs`` adjacent pairs are visualised
        (useful for quick sanity checks on long sequences).
    """
    try:
        import cv2 as _cv2
    except ImportError:
        raise ImportError("OpenCV (cv2) is required for debug_visualize_covisibility")

    os.makedirs(out_dir, exist_ok=True)

    n_pairs = len(sorted_order) - 1
    if max_pairs is not None:
        n_pairs = min(n_pairs, max_pairs)

    scores = []

    for pair_idx in range(n_pairs):
        idx_a = sorted_order[pair_idx]
        idx_b = sorted_order[pair_idx + 1]

        dm_a  = depthmaps[idx_a]
        dm_b  = depthmaps[idx_b]
        intr_a = intrinsics[idx_a]
        intr_b = intrinsics[idx_b]
        pose_a = poses[idx_a]
        pose_b = poses[idx_b]

        # Back-project both views
        pts_a = _backproject_depth(dm_a, intr_a, pose_a,
                                   subsample=subsample,
                                   depth_percentile=depth_percentile)
        pts_b = _backproject_depth(dm_b, intr_b, pose_b,
                                   subsample=subsample,
                                   depth_percentile=depth_percentile)

        # Compute covisibility score (reuse existing helper)
        consistent_ab, num_a = _recall_pts_in_view(
            pts_a, dm_b, intr_b, pose_b, depth_tol=depth_tol)
        consistent_ba, num_b = _recall_pts_in_view(
            pts_b, dm_a, intr_a, pose_a, depth_tol=depth_tol)
        total = num_a + num_b
        score = float(consistent_ab + consistent_ba) / float(total) if total > 0 else 0.0
        scores.append(score)

        # ---- prepare RGB canvases ----------------------------------------
        def _to_bgr(img):
            """Ensure uint8 BGR for cv2 drawing."""
            img = np.array(img, dtype=np.uint8)
            if img.ndim == 2:
                img = _cv2.cvtColor(img, _cv2.COLOR_GRAY2BGR)
            elif img.shape[2] == 3:
                # assume RGB → BGR
                img = img[:, :, ::-1].copy()
            return img

        rgb_a = _to_bgr(rgb_images[idx_a])
        rgb_b = _to_bgr(rgb_images[idx_b])
        H_a, W_a = rgb_a.shape[:2]
        H_b, W_b = rgb_b.shape[:2]

        # Resize B to match A's size for a uniform grid
        if (H_b, W_b) != (H_a, W_a):
            rgb_b_disp = _cv2.resize(rgb_b, (W_a, H_a))
        else:
            rgb_b_disp = rgb_b.copy()

        # ---- project A → B (draw on B's canvas) -------------------------
        proj_ab = rgb_b_disp.copy()
        proj_ba = rgb_a.copy()

        def _project_and_draw(pts_src, dm_tgt, intr_tgt, pose_tgt, canvas):
            """Project pts_src onto canvas (which corresponds to tgt view)."""
            if len(pts_src) == 0:
                return canvas
            H_c, W_c = canvas.shape[:2]
            fx, fy = intr_tgt[0, 0], intr_tgt[1, 1]
            cx, cy = intr_tgt[0, 2], intr_tgt[1, 2]

            pose_inv = np.linalg.inv(pose_tgt)
            ones = np.ones((len(pts_src), 1), dtype=np.float32)
            pts_h = np.concatenate([pts_src, ones], axis=1)
            pts_cam = (pose_inv @ pts_h.T).T[:, :3]

            z = pts_cam[:, 2]
            front = z > 0.0
            if front.sum() == 0:
                return canvas
            pts_cam_f = pts_cam[front]
            z_f = z[front]

            u = pts_cam_f[:, 0] * fx / z_f + cx
            v = pts_cam_f[:, 1] * fy / z_f + cy

            # Scale pixel coords if canvas was resized
            scale_x = W_c / dm_tgt.shape[1]
            scale_y = H_c / dm_tgt.shape[0]
            u_disp = u * scale_x
            v_disp = v * scale_y

            ui = np.round(u).astype(int)
            vi = np.round(v).astype(int)
            in_bounds = (ui >= 0) & (ui < dm_tgt.shape[1]) & \
                        (vi >= 0) & (vi < dm_tgt.shape[0])

            ui_d = np.round(u_disp).astype(int)
            vi_d = np.round(v_disp).astype(int)
            in_bounds_d = (ui_d >= 0) & (ui_d < W_c) & \
                          (vi_d >= 0) & (vi_d < H_c)

            for k in range(len(z_f)):
                if not in_bounds_d[k]:
                    color = (0, 0, 255)   # red = out of bounds
                elif not in_bounds[k]:
                    color = (0, 0, 255)
                else:
                    d_tgt_k = dm_tgt[vi[k], ui[k]]
                    if not np.isfinite(d_tgt_k) or d_tgt_k <= 0:
                        color = (0, 165, 255)  # orange = invalid tgt depth
                    elif abs(z_f[k] - d_tgt_k) / (d_tgt_k + 1e-6) <= depth_tol:
                        color = (0, 255, 0)    # green = consistent (co-visible)
                    else:
                        color = (0, 0, 255)    # red = depth inconsistent
                _cv2.circle(canvas, (int(ui_d[k]), int(vi_d[k])), 2, color, -1)
            return canvas

        proj_ab = _project_and_draw(pts_a, dm_b, intr_b, pose_b, proj_ab)
        proj_ba = _project_and_draw(pts_b, dm_a, intr_a, pose_a, proj_ba)

        # ---- assemble 2×2 grid ------------------------------------------
        # Resize all panels to the same size (H_a × W_a)
        def _resize_panel(img, H, W):
            if img.shape[:2] != (H, W):
                return _cv2.resize(img, (W, H))
            return img

        panel_tl = _resize_panel(rgb_a,    H_a, W_a)
        panel_tr = _resize_panel(rgb_b,    H_a, W_a)
        panel_bl = _resize_panel(proj_ab,  H_a, W_a)
        panel_br = _resize_panel(proj_ba,  H_a, W_a)

        # Add labels
        font      = _cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(0.4, W_a / 800)
        thickness  = max(1, int(W_a / 400))

        def _put_label(img, text):
            img = img.copy()
            (tw, th), _ = _cv2.getTextSize(text, font, font_scale, thickness)
            _cv2.rectangle(img, (4, 4), (tw + 8, th + 12), (0, 0, 0), -1)
            _cv2.putText(img, text, (6, th + 6), font, font_scale,
                         (255, 255, 255), thickness, _cv2.LINE_AA)
            return img

        panel_tl = _put_label(panel_tl, f"Frame A  (idx={idx_a})")
        panel_tr = _put_label(panel_tr, f"Frame B  (idx={idx_b})")
        panel_bl = _put_label(panel_bl,
            f"A pts -> B  recall={consistent_ab}/{num_a}"
            f"  ({consistent_ab/num_a*100:.1f}%)" if num_a > 0 else "A pts -> B  (no pts)")
        panel_br = _put_label(panel_br,
            f"B pts -> A  recall={consistent_ba}/{num_b}"
            f"  ({consistent_ba/num_b*100:.1f}%)" if num_b > 0 else "B pts -> A  (no pts)")

        top_row    = np.concatenate([panel_tl, panel_tr], axis=1)
        bottom_row = np.concatenate([panel_bl, panel_br], axis=1)
        grid       = np.concatenate([top_row, bottom_row], axis=0)

        # Score banner at the top
        banner_h = max(30, int(H_a * 0.06))
        banner   = np.zeros((banner_h, grid.shape[1], 3), dtype=np.uint8)
        score_text = (f"Pair {pair_idx:03d}  |  A={idx_a}  B={idx_b}  |  "
                      f"covisibility={score:.4f}")
        color_banner = (0, 200, 0) if score >= 0.1 else (0, 0, 200)
        _cv2.rectangle(banner, (0, 0), (banner.shape[1], banner_h), color_banner, -1)
        _cv2.putText(banner, score_text, (10, banner_h - 8),
                     font, font_scale * 1.2, (255, 255, 255),
                     thickness + 1, _cv2.LINE_AA)

        final_img = np.concatenate([banner, grid], axis=0)

        out_path = os.path.join(out_dir, f"pair_{pair_idx:03d}_A{idx_a}_B{idx_b}.png")
        _cv2.imwrite(out_path, final_img)
        debug_verbose(f"[covisibility debug] Saved {out_path}  score={score:.4f}")

    # ---- summary bar chart -----------------------------------------------
    _save_covisibility_summary(scores, sorted_order, out_dir)


def _save_covisibility_summary(
    scores: list,
    sorted_order: list,
    out_dir: str,
) -> None:
    """Save a bar-chart PNG summarising per-pair covisibility scores."""
    try:
        import cv2 as _cv2
    except ImportError:
        return

    n = len(scores)
    if n == 0:
        return

    W = max(800, n * 12 + 100)
    H = 300
    img = np.ones((H, W, 3), dtype=np.uint8) * 240  # light grey background

    bar_w   = max(2, (W - 100) // n)
    max_h   = H - 60
    low_thr = 0.1   # threshold below which a bar is coloured red

    for i, score in enumerate(scores):
        bar_h = int(score * max_h)
        x0    = 50 + i * bar_w
        x1    = x0 + bar_w - 1
        y0    = H - 30 - bar_h
        y1    = H - 30
        color = (0, 180, 0) if score >= low_thr else (0, 0, 200)
        _cv2.rectangle(img, (x0, y0), (x1, y1), color, -1)

    # Axes
    _cv2.line(img, (50, H - 30), (W - 10, H - 30), (0, 0, 0), 1)
    _cv2.line(img, (50, 10),     (50, H - 30),      (0, 0, 0), 1)

    # Y-axis labels
    font = _cv2.FONT_HERSHEY_SIMPLEX
    for tick in [0.0, 0.25, 0.5, 0.75, 1.0]:
        y = H - 30 - int(tick * max_h)
        _cv2.line(img, (46, y), (54, y), (0, 0, 0), 1)
        _cv2.putText(img, f"{tick:.2f}", (2, y + 4), font, 0.35,
                     (0, 0, 0), 1, _cv2.LINE_AA)

    # Title
    mean_score = float(np.mean(scores))
    low_count  = sum(1 for s in scores if s < low_thr)
    title = (f"Covisibility scores  |  n_pairs={n}  "
             f"mean={mean_score:.3f}  low(<{low_thr})={low_count}")
    _cv2.putText(img, title, (55, 22), font, 0.5, (0, 0, 0), 1, _cv2.LINE_AA)

    out_path = os.path.join(out_dir, "summary.png")
    _cv2.imwrite(out_path, img)
    debug_verbose(f"[covisibility debug] Summary saved to {out_path}")
