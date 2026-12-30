"""Shared sparse co-visibility graph and prefix-connected sampler.

The sampler enforces the streaming reconstruction invariant:

    every selected node after the anchor has an edge to at least one node in
    the already-selected prefix.

Sidecars use a compact directed CSR layout:

    format_version: scalar string
    node_ids:       int64 [N]          dataset-local view ids
    indptr:         int64 [N+1]
    indices:        int64 [M]          graph-node indices
    scores:         float32 [M]

Dataset-specific builders may add arbitrary metadata fields.
"""
from __future__ import annotations

import os
import os.path as osp
from collections import OrderedDict

import numpy as np

from .sampling import unique_first_balanced_pad


FORMAT_VERSION = "streaming_covis_csr_v1"

# Sidecars store int64 indices, but at runtime a graph-node index is bounded by
# the per-scene frame count, so int32 halves the resident size of the biggest
# array (Habitat caches ~1e6-edge graphs per scene, per dataloader worker).
INDEX_DTYPE = np.int32


class StreamingCovisGraph:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as z:
            fmt = str(np.asarray(z["format_version"]).item())
            if fmt != FORMAT_VERSION:
                raise ValueError(f"unexpected covis format {fmt!r}: {path}")
            self.node_ids = np.asarray(z["node_ids"], dtype=np.int64)
            self.indptr = np.asarray(z["indptr"], dtype=np.int64)
            self.indices = np.asarray(z["indices"], dtype=INDEX_DTYPE)
            self.scores = np.asarray(z["scores"], dtype=np.float32)
        if len(self.indptr) != len(self.node_ids) + 1:
            raise ValueError(f"bad CSR indptr in {path}")
        if len(self.indices) != len(self.scores):
            raise ValueError(f"bad CSR edge arrays in {path}")
        if len(self.node_ids) > np.iinfo(INDEX_DTYPE).max:
            raise ValueError(f"too many nodes for {INDEX_DTYPE} indices: {path}")
        self.id_to_node = {
            int(view_id): int(i) for i, view_id in enumerate(self.node_ids)
        }

    def neighbors(self, node, min_score):
        lo, hi = int(self.indptr[node]), int(self.indptr[node + 1])
        ids = self.indices[lo:hi]
        scores = self.scores[lo:hi]
        keep = scores >= float(min_score)
        return ids[keep], scores[keep]

    def node_index(self, view_id):
        view_id = int(view_id)
        if self.id_to_node is None:
            return view_id if 0 <= view_id < len(self.node_ids) else None
        return self.id_to_node.get(view_id)

    @classmethod
    def from_directed_edges(cls, node_ids, edge_src_ids, edge_dst_ids, scores):
        """Build an in-memory graph from dataset-local directed edge ids."""
        obj = object.__new__(cls)
        obj.node_ids = np.asarray(node_ids, dtype=np.int64)
        contiguous = np.array_equal(
            obj.node_ids, np.arange(len(obj.node_ids), dtype=np.int64)
        )
        if contiguous:
            src_nodes = np.asarray(edge_src_ids, dtype=np.int64)
            dst_nodes = np.asarray(edge_dst_ids, dtype=np.int64)
            obj.id_to_node = None
        else:
            obj.id_to_node = {
                int(view_id): int(i)
                for i, view_id in enumerate(obj.node_ids)
            }
            src_nodes = np.fromiter(
                (obj.id_to_node[int(x)] for x in edge_src_ids),
                dtype=np.int64,
            )
            dst_nodes = np.fromiter(
                (obj.id_to_node[int(x)] for x in edge_dst_ids),
                dtype=np.int64,
            )
        (
            obj.node_ids,
            obj.indptr,
            obj.indices,
            obj.scores,
        ) = edges_to_csr(obj.node_ids, src_nodes, dst_nodes, scores)
        obj.indices = obj.indices.astype(INDEX_DTYPE, copy=False)
        return obj


class StreamingCovisGraphCache:
    """Small per-worker LRU of immutable sidecar graphs."""

    def __init__(self, max_open=16):
        self.max_open = int(max_open)
        self._items = OrderedDict()

    def get(self, path):
        graph = self._items.pop(path, None)
        if graph is None:
            graph = StreamingCovisGraph(path)
        self._items[path] = graph
        while len(self._items) > self.max_open:
            self._items.popitem(last=False)
        return graph


def sample_streaming_frontier(
    graph,
    num_views,
    rng,
    *,
    anchor_node=None,
    min_score=0.2,
    score_power=2.0,
    max_attempts=64,
    allow_repeat=False,
    balanced_repeat=False,
):
    """Return graph-node ids in prefix-connected order, or ``None``.

    Candidate probability uses its strongest edge to the selected prefix.
    This is deliberately stochastic rather than farthest-point sampling:
    stronger overlap is preferred while different samples can explore
    different connected branches.
    """
    num_views = int(num_views)
    if num_views <= 0:
        raise ValueError("num_views must be positive")
    if len(graph.node_ids) == 0:
        return None
    anchors = (
        np.asarray([int(anchor_node)], dtype=np.int64)
        if anchor_node is not None
        else np.arange(len(graph.node_ids), dtype=np.int64)
    )
    for _ in range(max(1, int(max_attempts))):
        anchor = int(anchors[int(rng.integers(0, len(anchors)))])
        selected = [anchor]
        selected_mask = np.zeros(len(graph.node_ids), dtype=bool)
        selected_mask[anchor] = True
        frontier = np.zeros(len(graph.node_ids), dtype=bool)
        prefix_best = np.zeros(len(graph.node_ids), dtype=np.float32)

        neigh, scores = graph.neighbors(anchor, min_score)
        frontier[neigh] = True
        prefix_best[neigh] = np.maximum(prefix_best[neigh], scores)

        while len(selected) < num_views:
            candidates = np.flatnonzero(frontier & ~selected_mask)
            if len(candidates) == 0:
                break
            weights = np.power(
                np.maximum(prefix_best[candidates], 1e-8),
                float(score_power),
            ).astype(np.float64)
            weights /= weights.sum()
            pick = int(candidates[int(rng.choice(len(candidates), p=weights))])
            selected.append(pick)
            selected_mask[pick] = True
            frontier[pick] = False
            neigh, scores = graph.neighbors(pick, min_score)
            frontier[neigh] = True
            prefix_best[neigh] = np.maximum(prefix_best[neigh], scores)

        if len(selected) == num_views:
            return selected
        if allow_repeat and selected:
            if balanced_repeat:
                return unique_first_balanced_pad(selected, num_views)
            while len(selected) < num_views:
                selected.append(
                    selected[int(rng.integers(0, len(selected)))]
                )
            return selected
        if anchor_node is not None:
            # First attempt was the requested anchor. Subsequent attempts may
            # use any connected anchor in the same scene.
            anchors = np.arange(len(graph.node_ids), dtype=np.int64)
    return None


def sample_streaming_frontier_resilient(
    graph,
    num_views,
    rng,
    *,
    anchor_node=None,
    min_score=0.2,
    score_power=2.0,
    max_attempts=64,
    allow_repeat=False,
    pad_repeat=True,
    balanced_repeat=False,
    return_unique_count=False,
):
    """Bounded frontier sampling with explicit repeat-padding semantics.

    The first requested anchor is tried once; later attempts may use any graph
    node. The longest prefix-connected unique walk across all attempts is kept.
    If ``pad_repeat`` is true, that valid prefix is repeated to ``num_views``.
    ``return_unique_count`` makes the fallback observable without changing the
    view dictionary schema.
    """
    num_views = int(num_views)
    if num_views <= 0:
        raise ValueError("num_views must be positive")
    n_nodes = len(graph.node_ids)
    if n_nodes == 0:
        # Degenerate sidecar: let the caller apply its own fallback instead of
        # tripping over rng.integers(0, 0).
        return (None, 0) if return_unique_count else None
    # A stale sidecar can describe fewer nodes than the H5 it came from, in
    # which case the requested anchor is simply unusable.
    anchors = (
        [int(anchor_node)]
        if anchor_node is not None and 0 <= int(anchor_node) < n_nodes
        else []
    )
    best = []
    for attempt in range(max(1, int(max_attempts))):
        if attempt < len(anchors):
            anchor = anchors[attempt]
        else:
            anchor = int(rng.integers(0, n_nodes))
        selected = [anchor]
        selected_mask = np.zeros(len(graph.node_ids), dtype=bool)
        selected_mask[anchor] = True
        frontier = np.zeros(len(graph.node_ids), dtype=bool)
        prefix_best = np.zeros(len(graph.node_ids), dtype=np.float32)
        neigh, scores = graph.neighbors(anchor, min_score)
        frontier[neigh] = True
        prefix_best[neigh] = np.maximum(prefix_best[neigh], scores)
        while len(selected) < num_views:
            candidates = np.flatnonzero(frontier & ~selected_mask)
            if len(candidates) == 0:
                break
            weights = np.power(
                np.maximum(prefix_best[candidates], 1e-8),
                float(score_power),
            ).astype(np.float64)
            weights /= weights.sum()
            pick = int(candidates[int(rng.choice(len(candidates), p=weights))])
            selected.append(pick)
            selected_mask[pick] = True
            frontier[pick] = False
            neigh, scores = graph.neighbors(pick, min_score)
            frontier[neigh] = True
            prefix_best[neigh] = np.maximum(prefix_best[neigh], scores)
        if len(selected) > len(best):
            best = selected
        if len(best) == num_views:
            break
    n_unique = len(best)
    if not best:
        result = None
    elif n_unique == num_views:
        result = best
    elif pad_repeat or allow_repeat:
        if balanced_repeat:
            result = unique_first_balanced_pad(best, num_views)
        else:
            result = list(best)
            while len(result) < num_views:
                result.append(best[int(rng.integers(0, n_unique))])
    else:
        result = None
    return (result, n_unique) if return_unique_count else result


_REPEAT_LOG_INTERVAL = None


def _repeat_log_interval():
    global _REPEAT_LOG_INTERVAL
    if _REPEAT_LOG_INTERVAL is None:
        try:
            _REPEAT_LOG_INTERVAL = int(
                os.environ.get("COVIS_REPEAT_LOG_INTERVAL", "1000")
            )
        except ValueError:
            _REPEAT_LOG_INTERVAL = 1000
    return _REPEAT_LOG_INTERVAL


def _worker_tag():
    try:
        from torch.utils.data import get_worker_info

        info = get_worker_info()
    except Exception:
        return "main"
    return "main" if info is None else f"w{info.id}"


def record_covis_repeat(owner, num_views, n_unique, *, tag=None):
    """Count a repeat-padded sample and periodically report it.

    The counters live on the dataset instance, which during training is a fork
    inside a dataloader worker, so the parent process never observes them. The
    rate-limited line is therefore the only way repeat padding is visible;
    ``COVIS_REPEAT_LOG_INTERVAL=0`` silences it.
    """
    num_views = int(num_views)
    n_unique = int(n_unique)
    if n_unique >= num_views:
        return
    owner._covis_repeat_samples = getattr(owner, "_covis_repeat_samples", 0) + 1
    owner._covis_repeat_views = (
        getattr(owner, "_covis_repeat_views", 0) + num_views - n_unique
    )
    interval = _repeat_log_interval()
    if interval <= 0 or owner._covis_repeat_samples % interval:
        return
    if tag is None:
        tag = type(owner).__name__
        root = str(getattr(owner, "ROOT", "") or "")
        if root:
            tag = f"{tag}[{osp.basename(root.rstrip('/'))}]"
    print(
        f"[covis-repeat] {tag} {_worker_tag()}: "
        f"{owner._covis_repeat_samples} padded samples / "
        f"{owner._covis_repeat_views} padded views "
        f"(latest {num_views - n_unique}/{num_views})",
        flush=True,
    )


def sample_streaming_frontier_from_neighbors(
    anchor,
    num_views,
    rng,
    neighbor_fn,
    *,
    min_score=0.2,
    score_power=2.0,
    max_attempts=64,
    fallback_anchors=None,
    allow_repeat=False,
    balanced_repeat=False,
):
    """Prefix-connected sampling over a lazy ``neighbor_fn(node)`` graph.

    ``neighbor_fn`` returns ``(node_ids, scores)``. Node ids may be tuples,
    integers, or other hashable dataset-local identifiers.
    """
    anchors = [anchor]
    if fallback_anchors is not None:
        anchors.extend(list(fallback_anchors))
    if not anchors:
        return None
    for attempt in range(max(1, int(max_attempts))):
        root = anchors[0] if attempt == 0 else anchors[
            int(rng.integers(0, len(anchors)))
        ]
        selected = [root]
        selected_set = {root}
        frontier = {}

        def expand(node):
            ids, scores = neighbor_fn(node)
            for candidate, score in zip(ids, scores):
                candidate = (
                    tuple(int(x) for x in candidate)
                    if isinstance(candidate, (list, tuple, np.ndarray))
                    else int(candidate)
                )
                score = float(score)
                if (
                    candidate not in selected_set
                    and np.isfinite(score)
                    and score >= float(min_score)
                ):
                    frontier[candidate] = max(
                        score, frontier.get(candidate, -np.inf)
                    )

        expand(root)
        while len(selected) < int(num_views) and frontier:
            candidates = list(frontier)
            weights = np.asarray(
                [max(frontier[c], 1e-8) ** float(score_power)
                 for c in candidates],
                dtype=np.float64,
            )
            weights /= weights.sum()
            pick = candidates[int(rng.choice(len(candidates), p=weights))]
            frontier.pop(pick, None)
            selected.append(pick)
            selected_set.add(pick)
            expand(pick)
        if len(selected) == int(num_views):
            return selected
        if allow_repeat and selected:
            if balanced_repeat:
                return unique_first_balanced_pad(selected, int(num_views))
            while len(selected) < int(num_views):
                selected.append(
                    selected[int(rng.integers(0, len(selected)))]
                )
            return selected
    return None


def edges_to_csr(node_ids, src, dst, scores):
    """Convert directed edge arrays to sorted CSR arrays."""
    node_ids = np.asarray(node_ids, dtype=np.int64)
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float32)
    order = np.lexsort((-scores, src))
    src, dst, scores = src[order], dst[order], scores[order]
    indptr = np.zeros(len(node_ids) + 1, dtype=np.int64)
    np.add.at(indptr, src + 1, 1)
    np.cumsum(indptr, out=indptr)
    return node_ids, indptr, dst, scores


class H5StreamingCovisMixin:
    def _init_streaming_covis(
        self,
        *,
        covis_dirname="covis_matrix",
        covis_min_score=0.1,
        covis_score_power=2.0,
        covis_pad_repeat=True,
    ):
        self.covis_dirname = str(covis_dirname)
        self.covis_min_score = float(covis_min_score)
        self.covis_score_power = float(covis_score_power)
        self.covis_pad_repeat = bool(covis_pad_repeat)
        self._streaming_covis_cache = None
        self._covis_repeat_samples = 0
        self._covis_repeat_views = 0

    def _sample_h5_streaming_covis(
        self,
        h5_relpath,
        num_views,
        rng,
        *,
        anchor_local=None,
    ):
        if self._streaming_covis_cache is None:
            self._streaming_covis_cache = StreamingCovisGraphCache(16)
        sidecar = osp.join(
            self.ROOT,
            self.covis_dirname,
            osp.splitext(h5_relpath)[0] + ".npz",
        )
        if not osp.exists(sidecar):
            raise FileNotFoundError(
                f"missing required streaming-covis sidecar: {sidecar}"
            )
        graph = self._streaming_covis_cache.get(sidecar)
        if len(graph.node_ids) == 0:
            raise RuntimeError(
                f"streaming-covis sidecar has no nodes: {sidecar}"
            )
        chosen, n_unique = sample_streaming_frontier_resilient(
            graph,
            num_views,
            rng,
            anchor_node=(
                graph.node_index(int(anchor_local))
                if anchor_local is not None else None
            ),
            min_score=self.covis_min_score,
            score_power=self.covis_score_power,
            allow_repeat=self.allow_repeat,
            pad_repeat=self.covis_pad_repeat,
            balanced_repeat=(
                getattr(self, "_tiered_sampling_mode", None)
                == "tier_floor_repeat"
            ),
            return_unique_count=True,
        )
        if chosen is None:
            if getattr(self, "_strict_no_repeat", False):
                raise RuntimeError(
                    f"strict_n could not find {num_views} connected unique "
                    f"views in covis sidecar {sidecar}"
                )
            fallback = (
                graph.node_index(int(anchor_local))
                if anchor_local is not None else 0
            )
            if fallback is None:
                fallback = 0
            chosen = [int(fallback)] * int(num_views)
            n_unique = 1
        record_covis_repeat(self, num_views, n_unique)
        return graph.node_ids[np.asarray(chosen, dtype=np.int64)]
