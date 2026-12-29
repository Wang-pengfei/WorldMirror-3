"""H5-backed OmniGame multi-view loader.

Drop-in replacement for ``OmniGame_Multi``
when scenes have been packed by the native H5 packer.

Layout: one H5 per scene "{scene}.h5".
Schema: h5_common standard (rgb JPEG-95, depth f16 metres invalid=0 via the
OmniGame uint16 decode baked at pack time, normal uint8,
intrinsics/poses f32, normal_source="depth2normal").

IMPORTANT -- view selection parity: the source OmniGame_Multi has
``__len__ == #scenes`` and picks views RANDOMLY within a scene via
``rng.choice(n_frames)`` (NOT a sliding window / start_img_ids).  This loader
reproduces that exact selection so the same (idx, rng) yields the same frames.
"""
import os
import os.path as osp
import time

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

from wm_common.data.storage.frames import read_frame
from worldmirror3.datasets.common.multiview_dataset import MultiViewDataset
from worldmirror3.datasets.common.io_utils import barrier as _barrier, get_rank as _get_rank
from wm_common.data.storage.handles import H5FileCache
from worldmirror3.datasets.common.h5.views import copy_view as _copy_view

# Hard cap on _fetch_views recursion (empty/insufficient-frame retries). Must be
# > the same-scene retry threshold (5) so both retry paths can run; beyond it we
# raise to the base __getitem__ index-retry path instead of overflowing the stack.
_MAX_FETCH_ATTEMPTS = 12


class OmniGame_H5_Multi(MultiViewDataset):
    """H5-backed OmniGame.  Drop-in replacement for OmniGame_Multi."""

    CACHE_VERSION = 1

    # Per-frame intrinsics sanity thresholds.  A full-corpus sweep (10 278
    # scenes) showed three failure modes that spike the intrinsics loss:
    #   * fx <= 0 or ~0 (7 scenes)   -> FOV target flips sign / -> pi/2
    #   * fx >> 3000 (29 scenes)      -> FOV target near 0 while pred is ~1 rad
    #   * per-scene fx swing > 30%    -> mixed-focal batches
    # Normal-scene fx distribution: median ~650, p999 ~1355, max ~1844.
    # These bounds drop ~0.4% frames but eliminate the spikes.
    _FX_MIN = 100.0
    _FX_MAX = 3000.0

    def __init__(self, *args, ROOT, cam_name="cam_0", nvs_sample=True,
                 video=True, max_interval=25, video_prob=None,
                 block_shuffle=None, fix_interval_prob=None,
                 max_valid_depth_m=600.0, **kwargs):
        self.ROOT = ROOT
        self.cam_name = cam_name
        self.nvs_sample = nvs_sample
        self.is_metric = False  # relative depth (matches source)
        # ── Metric max-depth band filter ─────────────────────────────────────
        # OmniGame is a game engine: distant mountains / skyboxes render at
        # near-infinite depth. Even after the far-plane sky cut, a sparse handful
        # of such pixels (often <0.5% of a frame) sit at km-scale metric depth
        # and DOMINATE the avg-distance scale normalization -- e.g. scene
        # 058a2bdf210b_049: 0.36% of points blow the scene bbox from ~800 m to
        # ~18 km. We drop pixels whose METRIC depth exceeds max_valid_depth_m
        # (empirically 600 m: no scene loses >5% of valid pixels, median 0%,
        # matching the panorama convention). Metric depth = relative_h5_depth *
        # per-scene metric_scale (grafted into each H5 as attr "metric_scale"
        # from the official OmniWorld metadata CSV). Scenes without a grafted
        # scale skip the filter (relative-only, unchanged behaviour).
        # Set max_valid_depth_m<=0 or None to disable.
        self.max_valid_depth_m = (
            float(max_valid_depth_m) if max_valid_depth_m and max_valid_depth_m > 0 else None
        )
        self._metric_scale_cache = {}  # idx -> float scale or None
        # ── Temporal sampling schedule (extract_view_sequence) ───────────────
        # OmniGame footage IS ordered video (frame_NNNN monotonic; verified in
        # the packed H5 frame_names). The legacy loader just did
        # ``sorted(rng.choice(...))`` -> temporally-ordered frames with RANDOM
        # gaps, always flagged is_video=True. We now route selection through the
        # base extract_view_sequence so config can tune video_prob / block
        # shuffle / interval, and is_video reflects the ACTUAL ordering drawn
        # (mixed video/unordered), instead of a hardcoded lie.
        # Assign BEFORE super().__init__ so the base's unified fallback (which
        # only sets attrs it doesn't find) leaves these alone.
        self.video = video
        self.max_interval = max_interval
        # video_prob: honour explicit config; else 1.0 for pure-video, 0.5 mixed
        # (same convention as matrixcity_h5 / ase_h5).
        self.video_prob = video_prob if video_prob is not None else (1.0 if video else 0.5)
        self.block_shuffle = block_shuffle
        self.fix_interval_prob = fix_interval_prob if fix_interval_prob is not None else 0.5
        super().__init__(*args, **kwargs)
        self._load_data()
        self._h5_cache = None
        # idx -> np.ndarray of frame indices with sane intrinsics; populated
        # lazily on first fetch and reused within the worker.
        self._valid_frames_cache = {}

    def _cache_path(self):
        return osp.join(self.ROOT, f"cached_metadata_omnigame_h5_v{self.CACHE_VERSION}.h5")

    def _scan_scenes(self):
        return sorted(
            f[:-3] for f in os.listdir(self.ROOT)
            if f.endswith(".h5") and not f.startswith("cached_metadata_")
        )

    def _load_data(self):
        """Build the source-equivalent metadata: self.scenes (sorted scene
        names) + self.num_frames_list.  Mirrors OmniGame_Multi._load_metadata
        (__len__ == #scenes)."""
        cache_file = self._cache_path()
        rank = _get_rank()
        if osp.exists(cache_file):
            try:
                print(f"[OmniGame_H5][Rank {rank}] Loading cached metadata from {cache_file}")
                with h5py.File(cache_file, "r") as hf:
                    self.scenes = list(map(lambda x: x.decode("utf-8"), hf["scenes"][:]))
                    self.num_frames_list = [int(x) for x in hf["num_frames_list"][:]]
                    self.frame_names = [
                        [n.decode("utf-8") if isinstance(n, bytes) else str(n) for n in x]
                        for x in hf["frame_names"]
                    ]
                return
            except Exception as e:
                print(f"[OmniGame_H5][Rank {rank}] cache load failed: {e}; rebuild on rank 0")

        if rank == 0:
            scenes, num_frames_list, frame_names = [], [], []
            for scene in self._scan_scenes():
                h5p = osp.join(self.ROOT, scene + ".h5")
                try:
                    with h5py.File(h5p, "r", locking=False) as f:
                        num_imgs = int(f.attrs["num_frames"])
                        fnames = [
                            x.decode("utf-8") if isinstance(x, bytes) else str(x)
                            for x in f["frame_names"][:]
                        ]
                except Exception as e:
                    print(f"[OmniGame_H5] skip {h5p}: {e}")
                    continue
                scenes.append(scene)
                num_frames_list.append(num_imgs)
                frame_names.append(fnames)

            self.scenes = scenes
            self.num_frames_list = num_frames_list
            self.frame_names = frame_names
            self._write_cache(cache_file)

        _barrier()

        if rank != 0:
            for _ in range(10):
                if osp.exists(cache_file):
                    try:
                        with h5py.File(cache_file, "r") as hf:
                            self.scenes = list(map(lambda x: x.decode("utf-8"), hf["scenes"][:]))
                            self.num_frames_list = [int(x) for x in hf["num_frames_list"][:]]
                            self.frame_names = [
                                [n.decode("utf-8") if isinstance(n, bytes) else str(n) for n in x]
                                for x in hf["frame_names"]
                            ]
                        return
                    except Exception:
                        time.sleep(2)
                else:
                    time.sleep(2)
            raise RuntimeError(f"[OmniGame_H5][Rank {rank}] cache never appeared at {cache_file}")

    def _write_cache(self, cache_file):
        tmp = cache_file + f".tmp.{os.getpid()}"
        try:
            str_dt = h5py.string_dtype(encoding="utf-8")
            vlen_str = h5py.vlen_dtype(str_dt)
            with h5py.File(tmp, "w") as hf:
                hf.create_dataset("scenes", data=np.array(self.scenes, dtype=object),
                                  dtype=str_dt, compression="lzf", chunks=True)
                hf.create_dataset("num_frames_list",
                                  data=np.array(self.num_frames_list, dtype=np.int64),
                                  compression="lzf", chunks=True)
                ds = hf.create_dataset("frame_names", (len(self.frame_names),), dtype=vlen_str)
                for i, names in enumerate(self.frame_names):
                    ds[i] = np.array(names, dtype=object)
            os.replace(tmp, cache_file)
        except Exception as e:
            print(f"[OmniGame_H5] cache write failed: {e}")
            if osp.exists(tmp):
                try:
                    os.remove(tmp)
                except Exception:
                    pass

    def __len__(self):
        return len(self.scenes)

    def get_image_num(self):
        return int(sum(self.num_frames_list))

    def _get_h5(self, h5_path):
        if self._h5_cache is None:
            self._h5_cache = H5FileCache(max_open=8, libver="latest", swmr=False)
        return self._h5_cache.get(h5_path)

    def _get_valid_frames(self, idx, f):
        """Return frame indices whose GT intrinsics are safe to train on.

        Filters out fx outside [_FX_MIN, _FX_MAX] and, if the scene's
        surviving fx range still swings >30% of the mean (mixed-focal /
        zoom sequences), returns the empty array so the caller falls back
        to a new scene.
        """
        cached = self._valid_frames_cache.get(idx)
        if cached is not None:
            return cached
        K = f["intrinsics"][:]
        fx = K[:, 0, 0]
        fy = K[:, 1, 1]
        mask = (
            np.isfinite(fx) & np.isfinite(fy)
            & (fx >= self._FX_MIN) & (fx <= self._FX_MAX)
            & (fy >= self._FX_MIN) & (fy <= self._FX_MAX)
        )
        valid = np.flatnonzero(mask)
        if valid.size > 0:
            fx_v = fx[valid]
            swing = (fx_v.max() - fx_v.min()) / max(float(fx_v.mean()), 1e-6)
            if swing > 0.30:
                valid = np.empty(0, dtype=np.int64)
        self._valid_frames_cache[idx] = valid
        return valid

    def _get_metric_scale(self, idx, f):
        """Per-scene metric scale (float) grafted into the H5 as attr
        ``metric_scale``, or None when absent (relative-only scene). Cached per
        idx within the worker. Used only to convert the max-depth-band threshold
        into the H5's relative-depth units -- the stored depth is NOT rescaled.
        """
        cached = self._metric_scale_cache.get(idx, False)
        if cached is not False:
            return cached
        scale = None
        try:
            if f.attrs.get("has_metric_scale", False):
                s = float(f.attrs["metric_scale"])
                if np.isfinite(s) and s > 0:
                    scale = s
        except Exception:
            scale = None
        self._metric_scale_cache[idx] = scale
        return scale

    def _apply_max_depth_band(self, depthmap, scale):
        """Zero out pixels whose METRIC depth exceeds self.max_valid_depth_m.

        depthmap is the H5's RELATIVE depth; metric = relative * scale, so the
        cut is ``relative > max_valid_depth_m / scale``. Invalid (0) pixels are
        untouched. No-op when the filter is disabled or the scene has no scale.
        Operates in-place on a float32 copy and returns it.
        """
        if self.max_valid_depth_m is None or not scale:
            return depthmap
        thresh_rel = self.max_valid_depth_m / scale
        too_far = depthmap > thresh_rel
        if too_far.any():
            depthmap[too_far] = 0.0
        return depthmap

    def _fetch_views(self, idx, resolution, rng, num_views, attempts=0):
        # View selection reproduced EXACTLY from OmniGame_Multi._fetch_views,
        # then restricted to frames with sane GT intrinsics (see class docstring).
        # Bounded recursion: every retry path increments `attempts`; once it
        # exceeds _MAX_FETCH_ATTEMPTS we raise so the base __getitem__ error path
        # (fresh-index retry) takes over, instead of recursing until the
        # Python stack overflows on a broadly-empty/corrupt shard.
        if attempts > _MAX_FETCH_ATTEMPTS:
            raise RuntimeError(
                f"omnigame _fetch_views exceeded {_MAX_FETCH_ATTEMPTS} attempts "
                f"(scene idx={idx}); giving up to the base retry path."
            )
        scene = self.scenes[idx]

        scene_dir = osp.join(self.ROOT, scene)
        h5_path = scene_dir + ".h5"
        f = self._get_h5(h5_path)

        valid_frames = self._get_valid_frames(idx, f)
        if valid_frames.size == 0:
            new_idx = int(rng.integers(0, len(self)))
            return self._fetch_views(new_idx, resolution, rng, num_views, attempts + 1)

        n_valid = valid_frames.size
        # ── Temporal view selection via base extract_view_sequence ───────────
        # valid_frames is a (sorted) subset of the scene's frames that survived
        # the intrinsics-sanity filter; treat it as the ordered id list and draw
        # a sequence over it. Intervals are steps WITHIN this valid list (so a
        # dropped-frame gap never lands on a bad-intrinsics frame). For a clip
        # long enough to provide ``num_views`` distinct positions, constrain the
        # anchor to the prefix where all of them still fit; the old whole-clip
        # anchor draw needlessly sent long clips into the short-tail/repeat
        # branch whenever it landed near the end. Genuinely short clips are
        # retained (anchor at their first valid frame) and remain the common
        # sampler's responsibility -- do not discard ~25% of OmniGame scenes
        # merely because a 48-view batch needs repeats.
        ids_all = valid_frames.tolist()
        if n_valid >= num_views:
            max_start_pos = n_valid - num_views
            start_pos = int(rng.integers(0, max_start_pos + 1))
        else:
            start_pos = 0
        id_ref = int(valid_frames[start_pos])
        pos, ordered_video = self.extract_view_sequence(
            num_views, id_ref, ids_all, rng,
            max_interval=self.max_interval,
            video_prob=self.video_prob,
            fix_interval_prob=self.fix_interval_prob,
            block_shuffle=self.resolve_block_shuffle(self.block_shuffle),
        )
        chosen = [int(valid_frames[p]) for p in pos]

        metric_scale = self._get_metric_scale(idx, f)

        views = []
        for fi in chosen:
            image, depthmap, normal = read_frame(f, fi)
            # Drop distant-mountain / skybox pixels beyond the metric max-depth
            # band BEFORE crop+resize so the resize never interpolates a valid
            # near pixel against a km-scale outlier. No-op if the scene has no
            # grafted metric_scale or the filter is disabled.
            depthmap = self._apply_max_depth_band(depthmap, metric_scale)
            intrinsics = f["intrinsics"][fi].astype(np.float32)
            camera_pose = f["poses"][fi].astype(np.float32)

            image, depthmap, intrinsics, normal = self._apply_crop_and_resize(
                image, depthmap, intrinsics, resolution, rng=rng, info=fi,
                normalmap=normal,
            )

            if (depthmap > 0).sum() == 0 or not np.isfinite(camera_pose).all():
                continue  # skip this bad frame, keep collecting good ones
                          # (was `break`, which discarded all views if the FIRST
                          # chosen frame was bad -> spurious cross-scene fallback)

            rgb_name = f"frame_{fi:04d}.png"
            views.append(
                dict(
                    img=image,
                    depthmap=depthmap.astype(np.float32),
                    normals=normal,
                    camera_poses=camera_pose.astype(np.float32),
                    camera_intrs=intrinsics.astype(np.float32),
                    dataset="omnigame",
                    label=scene_dir,
                    instance=osp.join(scene_dir, "image", self.cam_name, rgb_name),
                    is_metric=self.is_metric,
                    is_video=ordered_video,
                    nvs_sample=self.nvs_sample,
                    scale_norm=True,
                    cam_align=True,
                )
            )

        if len(views) != num_views:
            # Pad within this scene when non-empty; re-fetch (same then random)
            # only when the scene yielded nothing.
            if views:
                while len(views) < num_views:
                    views.append(_copy_view(views[int(rng.integers(0, len(views)))]))
                return views
            if attempts >= 5:
                new_idx = int(rng.integers(0, len(self)))
                return self._fetch_views(new_idx, resolution, rng, num_views, attempts + 1)
            return self._fetch_views(idx, resolution, rng, num_views, attempts + 1)

        return views

    def __del__(self):
        try:
            if getattr(self, "_h5_cache", None) is not None:
                self._h5_cache.close_all()
        except Exception:
            pass
