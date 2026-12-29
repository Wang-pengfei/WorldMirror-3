"""Runtime Taskonomy RGB+surface co-visibility graph and balanced sampler.

The sidecars are built offline by
``python -m wm_common.datasets multiview build_taskonomy_covis``. Runtime sampling never
decodes RGB/depth and only touches the compact CSR NPZ.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


EXPECTED_FORMAT = "taskonomy_covis_rgb_surface_v4"


class TaskonomyCovisGraph:
    """Read-only per-building Taskonomy co-visibility sidecar."""

    def __init__(self, path):
        self.path = Path(path)
        with np.load(path, allow_pickle=False) as data:
            self.format_version = str(data["format_version"])
            if self.format_version != EXPECTED_FORMAT:
                raise ValueError(
                    f"{path}: expected {EXPECTED_FORMAT}, got "
                    f"{self.format_version}"
                )
            self.building = str(data["building"])
            self.source_ids = data["source_ids"].astype(np.int64)
            self.position_ids = data["node_position_ids"].astype(np.int64)
            self.centers = data["centers"].astype(np.float64)
            self.position_centers = data["position_centers"].astype(
                np.float64
            )
            self.indptr = data["indptr"].astype(np.int64)
            self.indices = data["indices"].astype(np.int64)
            self.scores = data["scores"].astype(np.float64)
            self.stats = json.loads(str(data["stats_json"]))
            self.config = json.loads(str(data["config_json"]))
        self.source_to_node = {
            int(source_id): node
            for node, source_id in enumerate(self.source_ids)
        }
        self.position_distance = np.linalg.norm(
            self.position_centers[:, None, :]
            - self.position_centers[None, :, :],
            axis=2,
        )
        self.views_per_position = np.bincount(
            self.position_ids,
            minlength=len(self.position_centers),
        )
        self._filtered_adjacency_cache = {}

    @property
    def n_nodes(self):
        return len(self.source_ids)

    def neighbours_with_scores(self, node, min_score):
        lo, hi = self.indptr[node : node + 2]
        indices = self.indices[lo:hi]
        scores = self.scores[lo:hi]
        keep = scores >= min_score
        return indices[keep], scores[keep]

    def neighbours(self, node, min_score):
        return self.neighbours_with_scores(node, min_score)[0]

    def filtered_adjacency(self, min_score):
        """Cache CSR rows filtered at the runtime sampling threshold."""
        key = float(min_score)
        cached = self._filtered_adjacency_cache.get(key)
        if cached is not None:
            return cached
        neighbours_by_node = []
        scores_by_node = []
        degree = np.zeros(self.n_nodes, dtype=np.float64)
        for node in range(self.n_nodes):
            neighbours, scores = self.neighbours_with_scores(
                node, min_score
            )
            neighbours_by_node.append(neighbours)
            scores_by_node.append(scores)
            degree[node] = len(neighbours)
        cached = (neighbours_by_node, scores_by_node, degree)
        self._filtered_adjacency_cache[key] = cached
        return cached


def sample_balanced_covis(
    graph,
    num_views,
    rng,
    *,
    min_score=0.25,
    max_views_per_position=5,
    max_position_diameter_m=12.0,
    max_attempts=256,
    successful_pool_size=1,
    repeat_penalty_power=1.2,
    fresh_position_bonus=1.5,
    spatial_temperature_m=4.0,
    score_temperature=0.15,
    anchor_position_id=None,
):
    """Sample a compact, connected, stochastic RGB+surface co-visible group.

    Hard constraints:
      * every new node has an edge >= ``min_score`` to the selected prefix;
      * at most ``max_views_per_position`` orientations per physical position;
      * pairwise camera-position diameter <= ``max_position_diameter_m``.

    The number of physical positions is not prescribed. Candidate probability
    favours stronger prefix overlap, smaller diameter growth, unused positions,
    lower position occupancy, and higher graph degree. It never selects a node
    merely because it is farthest.
    """
    num_views = int(num_views)
    max_views_per_position = int(max_views_per_position)
    if num_views <= 0:
        raise ValueError("num_views must be > 0")
    if max_views_per_position <= 0:
        raise ValueError("max_views_per_position must be > 0")
    if max_position_diameter_m <= 0:
        raise ValueError("max_position_diameter_m must be > 0")

    num_nodes = graph.n_nodes
    num_positions = len(graph.position_centers)
    if num_views > num_positions * max_views_per_position:
        return None

    neighbours_by_node, scores_by_node, degree = (
        graph.filtered_adjacency(min_score)
    )

    positions = graph.position_ids
    centers = graph.centers
    anchor_pool = np.flatnonzero(degree > 0)

    # Necessary metric-capacity check before retrying anchors.
    capped_capacity = np.minimum(
        graph.views_per_position, max_views_per_position
    )
    anchor_capacity = (
        graph.position_distance <= max_position_diameter_m + 1e-9
    ) @ capped_capacity
    anchor_pool = anchor_pool[
        anchor_capacity[positions[anchor_pool]] >= num_views
    ]
    if anchor_position_id is not None:
        anchor_pool = anchor_pool[
            positions[anchor_pool] == int(anchor_position_id)
        ]
    if len(anchor_pool) == 0:
        return None

    successful = []
    for attempt in range(int(max_attempts)):
        anchor = int(rng.choice(anchor_pool))
        selected = [anchor]
        selected_mask = np.zeros(num_nodes, dtype=bool)
        selected_mask[anchor] = True
        frontier_mask = np.zeros(num_nodes, dtype=bool)
        prefix_best = np.zeros(num_nodes, dtype=np.float64)
        position_counts = np.zeros(num_positions, dtype=np.int16)
        position_counts[int(positions[anchor])] = 1
        max_distance = np.linalg.norm(
            centers - centers[anchor], axis=1
        )
        current_diameter = 0.0
        parent_scores = []

        neighbours = neighbours_by_node[anchor]
        scores = scores_by_node[anchor]
        frontier_mask[neighbours] = True
        prefix_best[neighbours] = np.maximum(
            prefix_best[neighbours], scores
        )

        while len(selected) < num_views:
            candidate_mask = (
                frontier_mask
                & ~selected_mask
                & (
                    position_counts[positions]
                    < max_views_per_position
                )
                & (
                    max_distance
                    <= max_position_diameter_m + 1e-9
                )
                & (prefix_best >= min_score)
            )
            candidates = np.flatnonzero(candidate_mask)
            if len(candidates) == 0:
                break

            occupancy = position_counts[positions[candidates]].astype(
                np.float64
            )
            new_diameter = np.maximum(
                current_diameter, max_distance[candidates]
            )
            candidate_scores = prefix_best[candidates]

            weights = 1.0 / np.power(
                occupancy + 1.0, repeat_penalty_power
            )
            weights *= np.where(
                occupancy == 0, fresh_position_bonus, 1.0
            )
            weights *= np.exp(
                (candidate_scores - min_score) / score_temperature
            )
            weights *= np.exp(
                -new_diameter / spatial_temperature_m
            )
            weights *= np.sqrt(degree[candidates] + 1.0)
            weights = np.maximum(weights, 1e-12)
            weights /= weights.sum()

            pick_index = int(
                rng.choice(len(candidates), p=weights)
            )
            pick = int(candidates[pick_index])
            parent_scores.append(float(candidate_scores[pick_index]))
            current_diameter = float(new_diameter[pick_index])
            selected.append(pick)
            selected_mask[pick] = True
            frontier_mask[pick] = False
            position_counts[int(positions[pick])] += 1

            neighbours = neighbours_by_node[pick]
            scores = scores_by_node[pick]
            frontier_mask[neighbours] = True
            prefix_best[neighbours] = np.maximum(
                prefix_best[neighbours], scores
            )
            max_distance = np.maximum(
                max_distance,
                np.linalg.norm(centers - centers[pick], axis=1),
            )

        if len(selected) != num_views:
            continue

        parent_scores = np.asarray(parent_scores, dtype=np.float64)
        counts = position_counts[position_counts > 0]
        # num_views == 1 is valid (the training config allows one-view
        # batches), but then no parent edge is selected and parent_scores is
        # empty. NumPy percentile on an empty array raises
        # ``IndexError: index -1 is out of bounds for axis 0 with size 0``.
        # A singleton has no co-visibility edge to score, so use the neutral
        # threshold value for ranking/reporting while preserving the selected
        # anchor and position statistics.
        score_stats = (
            parent_scores
            if parent_scores.size
            else np.asarray([float(min_score)], dtype=np.float64)
        )
        quality = (
            float(np.percentile(score_stats, 10)),
            float(score_stats.mean()),
            int(len(counts)),
            -float(current_diameter),
            -int(counts.max()),
        )
        successful.append(
            (
                quality,
                selected,
                counts,
                score_stats,
                anchor,
                attempt + 1,
                current_diameter,
            )
        )
        if len(successful) >= int(successful_pool_size):
            break

    if not successful:
        return None

    (
        _quality,
        selected,
        counts,
        score_stats,
        anchor,
        attempts_used,
        current_diameter,
    ) = max(successful, key=lambda item: item[0])
    return selected, {
        "anchor_node": int(anchor),
        "anchor_position_id": int(positions[anchor]),
        "selected_positions": int(len(counts)),
        "views_per_position_min": int(counts.min()),
        "views_per_position_median": float(np.median(counts)),
        "views_per_position_max": int(counts.max()),
        "selected_position_diameter_m": float(current_diameter),
        "prefix_score_min": float(score_stats.min()),
        "prefix_score_p10": float(
            np.percentile(score_stats, 10)
        ),
        "prefix_score_median": float(np.median(score_stats)),
        "prefix_score_mean": float(score_stats.mean()),
        "attempts_used": int(attempts_used),
    }


def sample_balanced_covis_adaptive(
    graph,
    num_views,
    rng,
    *,
    min_score=0.25,
    fallback_min_score=0.20,
    max_views_per_position=5,
    adaptive_max_views_per_position=16,
    max_position_diameter_m=12.0,
    max_attempts=256,
    successful_pool_size=1,
    anchor_position_id=None,
):
    """Minimal-relaxation wrapper for dynamic view counts.

    The primary policy remains ``score>=0.25`` and at most 5 orientations per
    physical position. When a scene cannot fill a large dynamic ``num_views``,
    relax only what is necessary:

    1. keep score 0.25 and try position caps 5 -> 8 -> 16;
    2. as a final sparse-graph fallback, keep the selected cap at 16 and lower
       the frontier threshold to 0.20;
    3. never relax the hard 12m/18m position-diameter limit.

    This preserves the strong default on normal scenes while avoiding legacy
    point-local fallback merely because a small building has too few physical
    positions for ``num_views / 5``.
    """
    base_cap = int(max_views_per_position)
    max_cap = max(base_cap, int(adaptive_max_views_per_position))
    cap_schedule = []
    for cap in (base_cap, 8, 16, max_cap):
        cap = min(max_cap, max(base_cap, int(cap)))
        if cap not in cap_schedule:
            cap_schedule.append(cap)

    attempts_per_stage = max(32, int(max_attempts))
    stages = [(float(min_score), cap) for cap in cap_schedule]
    if fallback_min_score is not None:
        fallback = float(fallback_min_score)
        if fallback < float(min_score):
            stages.append((fallback, max_cap))

    # Use child RNGs so a failed relaxed stage cannot make later output depend
    # on how many random draws the previous implementation happened to use.
    for stage_index, (score, cap) in enumerate(stages):
        child_seed = int(
            rng.integers(0, np.iinfo(np.int64).max)
        ) ^ (stage_index * 0x9E3779B97F4A7C15 & ((1 << 63) - 1))
        child_rng = np.random.default_rng(child_seed)
        sampled = sample_balanced_covis(
            graph,
            num_views,
            child_rng,
            min_score=score,
            max_views_per_position=cap,
            max_position_diameter_m=max_position_diameter_m,
            max_attempts=attempts_per_stage,
            successful_pool_size=successful_pool_size,
            anchor_position_id=anchor_position_id,
        )
        if sampled is None:
            continue
        selected, stats = sampled
        stats.update(
            requested_min_score=float(min_score),
            effective_min_score=float(score),
            requested_max_views_per_position=base_cap,
            effective_max_views_per_position=int(cap),
            adaptive_stage=int(stage_index),
            used_score_fallback=bool(score < float(min_score)),
        )
        return selected, stats
    return None
