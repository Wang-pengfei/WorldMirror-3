"""Minimal runtime mixin for per-H5 streaming-covis sidecars."""
from __future__ import annotations

import os.path as osp

import numpy as np

from wm_common.data.streaming_covis import (
    StreamingCovisGraphCache,
    record_covis_repeat,
    sample_streaming_frontier_resilient,
)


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
