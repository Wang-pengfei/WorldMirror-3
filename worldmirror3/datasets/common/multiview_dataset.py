"""Shared sampling, augmentation and geometry for public H5 datasets."""

import copy
import itertools
import os

import cv2
import numpy as np

from wm_common.data.dynamic_sampler import compute_adjusted_resolution
from wm_common.data.sampling import sample_unique_first
from wm_common.data.multiview import MultiViewTransforms
from wm_common.data.mixture import BaseDataset
from wm_common.data.image import ImageAugmentation
from wm_common.data.novelview_sampler import ViewSamplingStrategy
from wm_common.data.depth_normals import Depth2Normal


_MAX_GETITEM_RETRIES = 8


class MultiViewDataset(MultiViewTransforms, BaseDataset):
    def __init__(
        self,
        *,
        num_views=None,
        split=None,
        resolution=None,
        transform=None,
        aug_crop=False,
        seed=42,
        allow_repeat=False,
        seq_aug_crop=0.0,
        patch_size=14,
        video_aug=False,
        depth2normal=True,
        depth_enhancement=False,
        normal_enhancement=False,
        skip_scenes=None,
        scale_norm_num_frames=0,
        video_prob=None,
        spatial_ordered_prob=0.9,
        spatial_inner_ordered_prob=None,
        block_shuffle=None,
        fix_interval_prob=None,
        max_interval=None,
    ):
        self.num_views = num_views
        self.max_dynamic_num_views = num_views
        self._tiered_sampling_mode = None
        self._strict_no_repeat = False
        self.split = split
        self._configure_resolution(resolution)

        if transform is None:
            transform = ImageAugmentation(apply_aug=False)
        if not callable(transform):
            raise TypeError("transform must be a callable such as ImageAugmentation(...) or None")
        self.transform = transform
        self.patch_size = int(patch_size)
        if self.patch_size <= 0:
            raise ValueError("patch_size must be positive")

        self.aug_crop = aug_crop
        self.seq_aug_crop = float(seq_aug_crop)
        if not 0.0 <= self.seq_aug_crop <= 1.0:
            raise ValueError("seq_aug_crop must be a probability in [0, 1]")
        self._seq_aug_crop_enabled = False
        if seed is None and int(os.environ.get("DETERMINISTIC", "0")):
            seed = 42
        self.seed = seed
        self.allow_repeat = allow_repeat
        self.video_aug = video_aug
        self.depth2normal = Depth2Normal() if depth2normal else None
        self.depth_enhancement = depth_enhancement
        self.normal_enhancement = normal_enhancement
        self.scale_norm_num_frames, self.scale_norm_num_frames_range = (
            self._parse_scale_norm_num_frames(scale_norm_num_frames)
        )
        # Some loaders set their own defaults before calling super().__init__.
        for key, value in (
            ("video_prob", video_prob),
            ("spatial_ordered_prob", spatial_ordered_prob),
            ("spatial_inner_ordered_prob", spatial_inner_ordered_prob),
            ("block_shuffle", block_shuffle),
            ("fix_interval_prob", fix_interval_prob),
            ("max_interval", max_interval),
        ):
            if not hasattr(self, key):
                setattr(self, key, value)
        self._skip_scenes = self._normalize_skip_scenes(skip_scenes)
        self._depth_enh_prob_ref = None
        self.viewsampler = ViewSamplingStrategy(seed=seed, video_aug=video_aug)
        self._last_good_index = None
        self._last_good_num_views = -1

    @staticmethod
    def _normalize_scene_name(name):
        """Trim mount-point + share-id from an absolute scene path so skip
        entries are portable across storage regions."""
        name = str(name)
        if not name.startswith("/"):
            return name
        parts = name.strip("/").split("/")
        if len(parts) <= 2:
            return name
        return "/".join(parts[2:])

    @classmethod
    def _normalize_skip_scenes(cls, skip_scenes):
        if not skip_scenes:
            return frozenset()
        return frozenset(cls._normalize_scene_name(s) for s in skip_scenes)

    def _is_scene_skipped(self, scene_name):
        """Match relative or absolute scene paths by whole trailing segments."""
        if not self._skip_scenes:
            return False
        cand = self._normalize_scene_name(scene_name).strip("/").split("/")
        for sk in self._skip_scenes:
            skp = sk.strip("/").split("/")
            n = min(len(cand), len(skp))
            if n and cand[-n:] == skp[-n:]:
                return True
        return False

    def _skip_cache_tag(self):
        """Short suffix encoding the current skip set, for embedding in a
        metadata-cache filename. Empty when nothing is skipped, so caches built
        without a skip list keep their original name."""
        if not self._skip_scenes:
            return ""
        import hashlib
        h = hashlib.md5(",".join(sorted(self._skip_scenes)).encode()).hexdigest()
        return "_skip" + h[:8]

    def __len__(self):
        return len(self.scenes)

    def configure_dynamic_view_sampling(self, max_num_views, mode=None):
        """Set the runtime N limit without rebuilding loader metadata."""
        self.max_dynamic_num_views = int(max_num_views)
        self._tiered_sampling_mode = mode
        self._strict_no_repeat = mode in {
            "strict_n",
            "tier_ceiling_strict",
        }
        # Metadata has already been built with the broad initialization
        # threshold, so changing this flag here affects runtime padding only.
        if mode == "tier_floor_repeat":
            self.allow_repeat = True
            if hasattr(self, "covis_pad_repeat"):
                self.covis_pad_repeat = True
        elif mode in {"strict_n", "tier_ceiling_strict"}:
            self.allow_repeat = False
            if hasattr(self, "covis_pad_repeat"):
                self.covis_pad_repeat = False

    def get_unique_view_capacities(self):
        """Unique selectable view count aligned with dataset indices."""
        from worldmirror3.datasets.common.h5.scene_capacity import (
            build_unique_view_capacity_vector,
        )

        return build_unique_view_capacity_vector(self)

    # Composition wrappers and samplers use one common method name.
    def get_capacity_vector(self):
        return self.get_unique_view_capacities()

    def _normalize_repeated_views(self, views, num_views):
        """Enforce strict uniqueness or balanced repeat at the common boundary."""
        if num_views is None:
            return views
        if not views:
            prefix = "strict_n " if self._strict_no_repeat else ""
            raise RuntimeError(f"{prefix}loader returned no views")

        unique = []
        seen = set()
        counts = {}
        identifiers_available = True
        for view in views:
            identifier = view.get("instance")
            if identifier is None:
                identifiers_available = False
                break
            identifier = str(identifier)
            counts[identifier] = counts.get(identifier, 0) + 1
            if identifier not in seen:
                seen.add(identifier)
                unique.append(view)

        if not identifiers_available:
            unique = list(views)

        has_repeat = identifiers_available and len(unique) < len(views)
        has_shortfall = len(views) < int(num_views)
        already_balanced = (
            has_repeat
            and len(views) == int(num_views)
            and max(counts.values()) - min(counts.values()) <= 1
        )
        if self._strict_no_repeat and (has_repeat or has_shortfall):
            raise RuntimeError(
                f"strict_n loader returned {len(unique)} unique views "
                f"({len(views)} total) for N={num_views}"
            )

        if self._tiered_sampling_mode == "tier_floor_repeat" and (
            has_shortfall or (has_repeat and not already_balanced)
        ):
            repeats = (int(num_views) + len(unique) - 1) // len(unique)
            balanced = (unique * repeats)[: int(num_views)]
            # Repeated dictionaries are mutated later (tensor conversion,
            # alignment and augmentation), so every slot needs its own copy.
            result = []
            used_objects = set()
            for view in balanced:
                marker = id(view)
                if marker in used_objects:
                    result.append(copy.deepcopy(view))
                else:
                    used_objects.add(marker)
                    result.append(view)
            return result

        if len(views) > int(num_views):
            return views[: int(num_views)]
        return views

    @staticmethod
    def shuffle_in_blocks(x, rng, block_shuffle):
        """Shuffle within positive-sized blocks; non-positive/None means full shuffle."""
        if block_shuffle is None or block_shuffle <= 0:
            return rng.permutation(x).tolist()
        blocks = [x[i : i + block_shuffle] for i in range(0, len(x), block_shuffle)]
        shuffled_blocks = [rng.permutation(block).tolist() for block in blocks]
        return [item for block in shuffled_blocks for item in block]

    @staticmethod
    def resolve_block_shuffle(block_shuffle):
        """Map loader ``block_shuffle`` to ``extract_view_sequence`` arg.

        None or <=0 => full permutation (None); positive => block size.
        """
        if block_shuffle is None or block_shuffle <= 0:
            return None
        return block_shuffle

    @staticmethod
    def sample_fixed_interval(rng, max_interval, sequence_length, num_steps):
        """Draw ONE interval for a sample, shared by all of its time points.

        The draw is uniform in ``[1, max_interval]`` after clamping to the
        largest interval that can fit ``num_steps`` gaps inside a sequence of
        ``sequence_length`` positions.  This is the spatial-sampler counterpart
        of temporal ``fix_interval_prob=1``: one sample gets one fixed random
        interval; the next sample draws again.

        Returns 1 for a single-time-point sample or a degenerate short sequence.
        """
        max_interval = max(1, int(max_interval or 1))
        sequence_length = max(1, int(sequence_length))
        num_steps = max(0, int(num_steps))
        if num_steps <= 0 or sequence_length <= 1:
            return 1
        fit_max = max(1, (sequence_length - 1) // num_steps)
        upper = min(max_interval, fit_max)
        return int(rng.integers(1, upper + 1))

    def sample_unique_first(self, candidates, num_views, rng, p=None, label="views"):
        return sample_unique_first(candidates, num_views, rng, p, label, strict=self._strict_no_repeat)

    @staticmethod
    def order_spatial_groups(
        groups,
        rng,
        spatial_ordered_prob=0.9,
        spatial_inner_ordered_prob=None,
    ):
        """Flatten spatial time-point groups, optionally permuting whole groups.

        A spatial sample is naturally a sequence of *time-point groups*, where
        one group contains all selected cameras/faces at the same time point.
        With probability ``spatial_ordered_prob`` the groups keep their temporal
        order and each group's camera/face order stays as sampled. Otherwise:

        * the time-point groups receive one full non-identity permutation; and
        * every group's internal camera/face items receive an independent full
          random permutation.

        This is intentionally independent from ``video_prob`` and from temporal
        ``block_shuffle``. It provides unordered spatial-time diversity without
        breaking synchronized multi-camera/panorama groups apart: the items of
        one time point remain contiguous even though their local order changes.

        Returns:
            (flat_items, groups_ordered). ``groups_ordered`` describes only
            the ordering of the spatial time-point groups. It is NOT
            automatically an ``is_video`` flag: multi-camera / multi-face
            spatial samples are not a pure single-camera video sequence and
            should normally emit ``is_video=False`` even when their groups are
            ordered.
        """
        assert 0.0 <= spatial_ordered_prob <= 1.0, (
            "spatial_ordered_prob should be in [0, 1], got "
            f"{spatial_ordered_prob}"
        )
        groups = [list(group) for group in groups if len(group) > 0]
        groups_ordered = rng.random() < spatial_ordered_prob
        if not groups_ordered and len(groups) > 1:
            # ``spatial_ordered_prob`` is the probability of the ACTUAL output
            # remaining ordered. With only a few time points, an unconstrained
            # permutation has a non-negligible identity chance (1/2 for two
            # groups, 1/6 for three), so reject identity permutations.
            identity = np.arange(len(groups))
            for _ in range(16):
                order = rng.permutation(len(groups))
                if not np.array_equal(order, identity):
                    break
            else:
                order = np.roll(identity, 1)
            groups = [groups[int(i)] for i in order]
        # ``None`` preserves the historical behaviour: when time-point groups
        # are shuffled, their internal camera order is shuffled too. Datasets
        # with a meaningful topology (e.g. cubemap faces) may decouple this via
        # an explicit probability, normally 1.0.
        inner_ordered = (
            groups_ordered
            if spatial_inner_ordered_prob is None
            else rng.random() < float(spatial_inner_ordered_prob)
        )
        if not inner_ordered:
            groups = [
                [group[int(i)] for i in rng.permutation(len(group))]
                if len(group) > 1 else group
                for group in groups
            ]
        flat = [item for group in groups for item in group]
        return flat, groups_ordered

    def extract_view_sequence(
        self,
        num_views,
        id_ref,
        ids_all,
        rng,
        min_interval=1,
        max_interval=25,
        video_prob=0.5,
        fix_interval_prob=0.5,
        block_shuffle=None,
    ):
        """Sample temporal positions, then independently decide their order.

        The three decisions made here are deliberately decoupled:

        1. ``fix_interval_prob`` chooses fixed-vs-variable temporal spacing.
        2. Frame positions are generated (and short sequences are repeated)
           without consulting ``video_prob``.
        3. ``video_prob`` chooses whether the final positions stay ordered or
           are shuffled (optionally within ``block_shuffle``-sized blocks).

        Consequently ``video_prob=0.9`` means approximately 90% ordered output
        for every non-degenerate sequence length.  It no longer changes which
        short-sequence/revisit algorithm is used, and ``video_prob=1.0`` is not
        a special control-flow value.

        Parameters:
            num_views: Total number of views required in output sequence
            id_ref: Starting reference identifier for sequence generation
            ids_all: Complete list of available identifiers
            rng: Random number generator instance for stochastic operations
            min_interval: Minimum spacing between consecutive views
            max_interval: Maximum spacing between consecutive views
            video_prob: Probability that the final temporal positions remain
                ordered. With probability ``1-video_prob`` the same sampled
                positions are shuffled.
            fix_interval_prob: Probability of using one fixed interval shared
                by all temporal gaps. This draw is independent of video_prob.
            block_shuffle: Size of blocks for shuffle operation, None for full shuffle

        Returns:
            Tuple of (position_list, is_video_flag) where position_list contains indices
            into ids_all and is_video_flag indicates temporal ordering
        """
        assert isinstance(num_views, (int, np.integer)) and num_views > 0, (
            f"num_views should be a positive integer, got {num_views!r}"
        )
        assert min_interval > 0, f"min_interval should be > 0, got {min_interval}"
        assert (
            min_interval <= max_interval
        ), f"min_interval should be <= max_interval, got {min_interval} and {max_interval}"
        assert 0.0 <= video_prob <= 1.0, (
            f"video_prob should be in [0, 1], got {video_prob}"
        )
        assert 0.0 <= fix_interval_prob <= 1.0, (
            f"fix_interval_prob should be in [0, 1], got {fix_interval_prob}"
        )

        # Accept lists, tuples, and numpy arrays while preserving the existing
        # contract: returned values are POSITIONS into ids_all, not ids_all's
        # values themselves.
        ids_all = list(ids_all)
        assert len(ids_all) > 0, "ids_all should not be empty"
        assert id_ref in ids_all
        pos_ref = ids_all.index(id_ref)

        if num_views == 1:
            return [pos_ref], False

        # The two Bernoulli draws are independent and apply uniformly to long,
        # exact-fit, near-tail, and genuinely short sequences.
        use_fixed_interval = rng.random() < fix_interval_prob
        is_video = rng.random() < video_prob

        sequence_length = len(ids_all)
        num_steps = num_views - 1

        if sequence_length >= num_views:
            # If id_ref is too close to the tail, shift only as far backward as
            # needed to fit num_views distinct positions. This replaces the old
            # short-tail/revisit branch and keeps long sequences duplicate-free.
            max_legal_start = sequence_length - num_views
            start_pos = min(pos_ref, max_legal_start)
            remaining = sequence_length - 1 - start_pos

            # A requested min_interval may be impossible near the tail (for
            # example exact-fit N frames with min_interval=2). Relax it only to
            # the largest feasible common minimum; normal callers use 1.
            fit_interval = max(1, remaining // num_steps)
            # Dynamic per-sample upper bound.  It depends on BOTH the current
            # view count and the positions still available after start_pos:
            #
            #   effective_max <= floor(remaining / (num_views - 1))
            #
            # so even the largest allowed interval can be used for every gap
            # without running past the sequence. This is important when
            # num_views changes dynamically during training.
            effective_max = max(
                1, min(int(max_interval), fit_interval)
            )
            effective_min = min(int(min_interval), effective_max)

            if use_fixed_interval:
                # One interval shared by every point, clamped so all num_views
                # fit. This directly answers the large-max_interval case:
                # interval can never exceed remaining // num_steps.
                interval = int(
                    rng.integers(effective_min, effective_max + 1)
                )
                intervals = [interval] * num_steps
            else:
                # Every variable gap uses the same dynamically clamped range.
                # Since effective_max * num_steps <= remaining, arbitrary draws
                # from this range always fit without overflow or fill-in.
                intervals = rng.integers(
                    effective_min,
                    effective_max + 1,
                    size=num_steps,
                ).astype(int).tolist()

            pos = list(itertools.accumulate([start_pos] + intervals))
        else:
            # A truly short sequence cannot provide num_views distinct camera
            # positions. Use every real position, repeat them as evenly as
            # possible, and leave only the FINAL ordering to video_prob.
            if self._strict_no_repeat:
                raise RuntimeError(
                    f"strict_n selected {sequence_length}-view sequence for "
                    f"N={num_views}; capacity metadata is inconsistent"
                )
            base_pos = list(range(sequence_length))
            repeats = (num_views + sequence_length - 1) // sequence_length
            pos = (base_pos * repeats)[:num_views]

            # A one-position sample has no meaningful temporal order. Keep the
            # historical False flag even though sorting/shuffling is a no-op.
            if sequence_length == 1:
                is_video = False

        if is_video:
            pos = sorted(pos)
        else:
            pos = self.shuffle_in_blocks(pos, rng, block_shuffle)

        assert len(pos) == num_views
        assert all(0 <= p < sequence_length for p in pos)
        return pos, is_video

    @staticmethod
    def _parse_scale_norm_num_frames(spec):
        """Normalize the ``scale_norm_num_frames`` argument.

        Returns a ``(base, range)`` tuple where:
          * ``base`` (int) is a representative value used for the *enable* check
            (``> 1`` means the feature is active). For a range it is ``lo``.
          * ``range`` is ``None`` for the fixed-int case, or an inclusive
            ``(lo, hi)`` int tuple for the per-sample random case.

        Accepts: ``None`` / ``0`` / int / ``[lo, hi]`` / ``(lo, hi)``.
        A one-element list ``[n]`` is treated as the fixed int ``n``.
        """
        if spec is None:
            return 0, None
        if isinstance(spec, (list, tuple)):
            vals = [int(x) for x in spec]
            if len(vals) == 0:
                return 0, None
            if len(vals) == 1:
                return int(vals[0] or 0), None
            lo, hi = int(min(vals[0], vals[1])), int(max(vals[0], vals[1]))
            if lo == hi:
                return lo, None
            return lo, (lo, hi)
        return int(spec or 0), None

    def _draw_scale_norm_num_frames(self):
        """Choose a fixed prefix or sample uniformly from an inclusive range."""
        if self.scale_norm_num_frames_range is None:
            return self.scale_norm_num_frames
        lo, hi = self.scale_norm_num_frames_range
        return int(self._rng.integers(lo, hi + 1))

    def generate_statistics(self):
        """Generate string summary of dataset statistics."""
        return f"{len(self)} groups of views"

    def __repr__(self):
        return (
            f"""{type(self).__name__}({self.generate_statistics()},
            {self.split=},
            {self.seed=},
            {self.transform=})""".replace(
                "self.", ""
            )
            .replace("\n", "")
            .replace("   ", "")
        )

    def _fetch_views(self, idx, *args, **kwargs):
        """Abstract method to be implemented by subclasses for retrieving view data."""
        raise NotImplementedError()

    def set_depth_enhancement_prob_ref(self, prob_ref):
        self._depth_enh_prob_ref = prob_ref

    def get_depth_enhancement_probability(self) -> float:
        if not self.depth_enhancement and not self.normal_enhancement:
            return 0.0
        if self._depth_enh_prob_ref is None:
            return 1.0
        return float(np.clip(self._depth_enh_prob_ref.value, 0.0, 1.0))

    def __getitem__(self, index):
        """Accept an index or ``(index, aspect_ratio, (views, source_views), pixels)``."""
        if isinstance(index, (tuple, list, np.ndarray)):
            idx, aspect_ratio, (num_views, source_views), npixels = index
        else:
            idx, aspect_ratio, num_views, source_views, npixels = index, 1.0, None, None, None
        idx = int(idx)
        if not 0 <= idx < len(self):
            raise IndexError(f"{type(self).__name__} index out of range: {idx}")
        if num_views is None:
            num_views = self.num_views
        if num_views is None or num_views < 1 or (
            self.max_dynamic_num_views is not None and num_views > self.max_dynamic_num_views
        ):
            raise ValueError(f"Invalid view count {num_views} for {type(self).__name__}")
        if source_views is None:
            source_views = max(num_views - 1, 1)
        if npixels is None and self._resolution is None:
            npixels = 200_000
        resolution = compute_adjusted_resolution(
            self._resolution, 1.0 if aspect_ratio is None else aspect_ratio, self.patch_size, npixels
        )

        # Never return a prior batch's tensors: view count and shape can change
        # on every call. Re-decode a known-good index at most once, last.
        retry_rng = None
        for attempt in range(_MAX_GETITEM_RETRIES + 2):
            try:
                views = self._load_sample(idx, resolution, num_views, source_views)
            except NotImplementedError:
                raise
            except (OSError, ValueError, IndexError, KeyError, RuntimeError, AssertionError,
                    np.linalg.LinAlgError, cv2.error):
                if self._strict_no_repeat or attempt > _MAX_GETITEM_RETRIES:
                    raise
                if attempt == _MAX_GETITEM_RETRIES:
                    if self._last_good_index is None:
                        raise
                    idx = self._last_good_index
                else:
                    # An independent stream avoids cycling between failed indices
                    # when the per-index sampling RNG is deterministic.
                    if retry_rng is None:
                        seed = None if self.seed is None else self.seed + idx
                        retry_rng = np.random.default_rng(seed)
                    if len(self) > 1:
                        idx = (idx + int(retry_rng.integers(1, len(self)))) % len(self)
                continue
            if num_views >= self._last_good_num_views:
                self._last_good_index = idx
                self._last_good_num_views = num_views
            return views

    def _configure_resolution(self, resolution):
        """Parse and validate resolution specification, storing as width-height tuple.

        Parameters:
            resolution: Either integer for square resolution or tuple of (width, height)
        """
        if resolution is None:
            self._resolution = None
            return
        if isinstance(resolution, int):
            width = height = resolution
        else:
            width, height = resolution
        assert isinstance(
            width, int
        ), f"Bad type for {width=} {type(width)=}, should be int"
        assert isinstance(
            height, int
        ), f"Bad type for {height=} {type(height)=}, should be int"
        self._resolution = (width, height)
