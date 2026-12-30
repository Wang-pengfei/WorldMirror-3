"""Token-budget batches for the public multi-view and single-view H5 mixtures."""
from __future__ import annotations

from itertools import islice

import numpy as np
from torch.utils.data import DistributedSampler, Sampler

from ..plan import BatchPlan, Slot


def compute_adjusted_resolution(resolution, aspect_ratio, patch_size, npixels):
    """Calculate final resolution from aspect ratio and pixel count constraints.

    When npixels is specified, computes resolution satisfying both pixel count and aspect ratio,
    then aligns to patch_size grid. Otherwise returns original resolution unchanged.

    Parameters:
        resolution: Base resolution tuple (width, height)
        aspect_ratio: Target width to height ratio
        patch_size: Grid alignment size for dimension snapping
        npixels: Target total pixel count, or None to skip adjustment

    Returns:
        Tuple of (adjusted_width, adjusted_height)
    """
    if npixels is not None:
        if npixels <= 0 or aspect_ratio <= 0 or patch_size <= 0:
            raise ValueError("npixels, aspect_ratio and patch_size must be positive")
        W_d_H = aspect_ratio
        H = int((npixels / W_d_H) ** 0.5)
        W = int(W_d_H * H)
        H = max(1, H // patch_size) * patch_size
        W = max(1, W // patch_size) * patch_size
        return (W, H)
    else:
        return resolution


class TokenBasedDynamicBatchSampler(Sampler):
    """Shard each route by scene; draw the same batch shape on every rank.

    Each item is ``(index, aspect_ratio, (views, source_views), target_pixels)``.
    DistributedSampler pads each route to equal lengths. A separate epoch RNG
    therefore gives identical shapes without collectives during worker prefetch.
    """

    def __init__(
        self,
        sampler: DistributedSampler | None,
        min_view_size: int = 1,
        max_view_size: int = 64,
        *,
        sv_sampler: DistributedSampler | None = None,
        aspect_ratio_range=(0.5, 2.0),
        num_pixels_range=(100_000, 300_000),
        max_img_tokens: int = 40_000,
        patch_size: int = 16,
        decay: float = 0.5,
        allview_p: float = 0.2,
    ):
        if not 1 <= min_view_size <= max_view_size:
            raise ValueError("Expected 1 <= min_view_size <= max_view_size")
        if not 0 < aspect_ratio_range[0] <= aspect_ratio_range[1]:
            raise ValueError("Invalid aspect_ratio_range")
        if not 0 < num_pixels_range[0] <= num_pixels_range[1] or min(max_img_tokens, patch_size) < 1:
            raise ValueError("Invalid pixel or token budget")
        if not 0 <= allview_p <= 1:
            raise ValueError("allview_p must be in [0, 1]")
        self.min_view_size, self.max_view_size = min_view_size, max_view_size
        self.aspect_ratio_range, self.num_pixels_range = aspect_ratio_range, num_pixels_range
        self.max_img_tokens, self.patch_size = max_img_tokens, patch_size
        self.decay, self.allview_p = decay, allview_p
        self.routes = {}
        if sampler is not None and len(sampler):
            self.routes["multi"] = (sampler, 0)
        if sv_sampler is not None and len(sv_sampler):
            # Offsets index the global concatenation, not this rank's slice.
            offset = len(sampler.dataset) if sampler is not None else 0
            self.routes["single"] = (sv_sampler, offset)
        if not self.routes:
            raise ValueError("At least one non-empty H5 route is required")
        if aspect_ratio_range[0] == aspect_ratio_range[1] and num_pixels_range[0] == num_pixels_range[1]:
            w, h = compute_adjusted_resolution(None, aspect_ratio_range[0], patch_size, num_pixels_range[0])
            for route in self.routes:
                self._check_budget(route, 1 if route == "single" else min_view_size, w, h)
        # Lightning advances batch_sampler.sampler before each training epoch.
        self.sampler = next(iter(self.routes.values()))[0]
        if any((s.rank, s.num_replicas) != (self.sampler.rank, self.sampler.num_replicas)
               for s, _ in self.routes.values()):
            raise ValueError("Mixed routes must use the same rank and replica count")
        self.sequence_version = 2
        self.start_batch = 0
        self.set_epoch(0)

    def _check_budget(self, route, views, w, h):
        required = views * (w // self.patch_size) * (h // self.patch_size)
        if required > self.max_img_tokens:
            raise ValueError(
                f"{route}: {views} views at {w}x{h} need {required} tokens, "
                f"exceeding max_img_tokens={self.max_img_tokens}"
            )

    @property
    def epoch(self):
        return self.sampler.epoch

    def set_epoch(self, epoch: int) -> None:
        for sampler, _ in self.routes.values():
            sampler.set_epoch(epoch)
            if hasattr(sampler.dataset, "set_epoch"):
                sampler.dataset.set_epoch(epoch)

    def _sample_shape(self, rng):
        ratio = float(rng.uniform(*self.aspect_ratio_range))
        pixels = int(rng.integers(self.num_pixels_range[0], self.num_pixels_range[1] + 1))
        w, h = compute_adjusted_resolution(None, ratio, self.patch_size, pixels)
        tokens = (w // self.patch_size) * (h // self.patch_size)
        capacity = min(self.max_view_size, self.max_img_tokens // tokens)
        views = int(rng.integers(self.min_view_size, max(self.min_view_size, capacity) + 1))
        sources = views
        if views > 2 and rng.random() >= self.allview_p:
            start = max(self.min_view_size, views // 2)
            if start < views:
                weights = [(i - start + 1) ** self.decay for i in range(start, views)]
                sources = int(rng.choice(range(start, views), p=np.array(weights) / sum(weights)))
        return ratio, pixels, capacity, views, sources

    def __iter__(self):
        # Replay cheap index/shape draws, not H5 reads or prefetched batches.
        return (batch.native_indices() for batch in self.plans())

    def plans(self):
        """Iterate replayable requests before source-specific frame resolution."""
        return islice(self._batches(), self.start_batch, None)

    def _batches(self):
        self.set_epoch(self.epoch)
        rng = np.random.default_rng(self.epoch + 777)
        # Unversioned H5 checkpoints primed the RNG and drew even for one route.
        legacy = self.sequence_version == 1
        if legacy:
            self._sample_shape(rng)
        streams = {key: iter(sampler) for key, (sampler, _) in self.routes.items()}
        sizes = {key: len(sampler) for key, (sampler, _) in self.routes.items()}
        step = 0
        while streams:
            if len(streams) == 2:
                p_multi = sizes["multi"] / (sizes["multi"] + sizes["single"])
                route = "multi" if rng.random() < p_multi else "single"
            else:
                route = next(iter(streams))
                if legacy:
                    rng.random()
            ratio, pixels, capacity, views, sources = self._sample_shape(rng)
            if route == "single":
                views = sources = 1
            # A single image may fit even if a multi-view batch would not.
            batch_size = max(1, capacity // views)
            offset = self.routes[route][1]
            batch = [
                Slot(int(index + offset))
                for index in islice(streams[route], batch_size)
            ]
            if len(batch) < batch_size:
                del streams[route]
            if batch:
                w, h = compute_adjusted_resolution(None, ratio, self.patch_size, pixels)
                self._check_budget(route, views, w, h)
                yield BatchPlan(step, self.sampler.rank, w, h, views, sources, tuple(batch),
                                self.epoch, ratio, pixels)
                step += 1

    def __len__(self):
        # Upper bound: the actual count depends on the per-epoch resolutions.
        return sum(len(sampler) for sampler, _ in self.routes.values())
