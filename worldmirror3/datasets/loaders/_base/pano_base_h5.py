"""Shared Holo360D and PanoCARLA perspective-face loader.

Each scene/clip stores JPEG RGB, metric z-depth, camera intrinsics, c2w poses
and optional normals under ``cube_<size>`` or ``face21_<size>``. H5 rows are
face-major (``face * num_frames + frame``), while sampling uses frame-major
indices to keep all synchronized faces together.
"""

from __future__ import annotations

import os
import os.path as osp
import time
from typing import List

import h5py
import numpy as np
from wm_common.data.storage.frames import CorruptRGB, FrameReader

try:
    import hdf5plugin  # noqa: F401   register custom HDF5 filters if needed
except Exception:
    pass

from worldmirror3.datasets.common.h5.views import copy_view, polar_face_weights
from wm_common.data.storage.handles import H5FileCache
from worldmirror3.datasets.common.h5.scene_capacity import unique_first_balanced_pad
from worldmirror3.datasets.common.io_utils import load_or_build_cache
from worldmirror3.datasets.common.multiview_dataset import MultiViewDataset


_GROUP_NAMES = {"cube_720", "face21_720", "cube_600", "face21_600"}


def cube_streaming_face_indices(face_names):
    """Return a safe adjacent-ring cube order derived from stored face names.

    Supported packer conventions:
      * direction labels: ``front, back, right, left, up, down``;
      * Holo360D/PanoCARLA: ``+X, -X, +Y, -Y, up, down``.

    Unknown conventions keep their stored order rather than silently applying
    an index permutation that may be geometrically wrong.
    """
    if not face_names:
        return []
    names = [str(x) for x in face_names]
    lookup = {name.lower(): i for i, name in enumerate(names)}
    orders = (
        ("front", "right", "back", "left", "up", "down"),
        ("+x", "+y", "-x", "-y", "up", "down"),
    )
    for order in orders:
        if all(name in lookup for name in order):
            return [lookup[name] for name in order]
    return list(range(len(names)))


class PanoBase_H5_Multi(MultiViewDataset):
    """Index and sample temporal, spatial and random views from panoramas.

    Args
    ----
    ROOT  : str
        Directory containing per-scene or per-clip H5 files.
    group : str, default ``"cube_720"``
        Which face group to read inside each H5:
            * ``"cube_*"``   → 6 faces / frame  (FOV=95°)
            * ``"face21_*"`` → 21 faces / frame (FOV=90°)
        Aliases ``"cube"`` / ``"face21"`` are accepted.
    split : str
        Informational only ("train" / "val" / "all").
    min_frames_per_scene : int, default 1
        Drop H5 files with fewer aligned frames than this.
    max_open_files : int, default 8
        H5 file LRU cache size (per process).
    """

    DATASET_NAME = "pano_base"
    _FACE_SIZE = 720
    _CACHE_PREFIX = "pano_base"
    _LOG_TAG = "PanoBase_H5"

    # Multi-Face Panorama's "cameras" here are cubemap faces of a single panorama, so
    # the 6/21 faces of ONE frame share the same camera center (only the
    # rotation differs). This is the opposite of AD multi-cam rigs where
    # each cam sits at a distinct rig position. We therefore make
    # `_sample_spatial` always cover >=2 frames when the trajectory allows
    # -- otherwise "spatial" would collapse to a zero-baseline batch.
    _DEFAULT_SAMPLE_PROBS = {
        "random":   0.4,   # unconstrained (face, frame) draws
        "temporal": 0.4,   # single face, video sequence over frames
        "spatial":  0.2,   # k frames × all faces (surround per frame, was `mixed`)
    }

    def __init__(self, *args,
                 split: str = "train",
                 ROOT: str,
                 group: str = "cube_720",
                 min_frames_per_scene: int = 1,
                 max_open_files: int = 8,
                 min_frames: int | None = None,
                 max_frames: int | None = None,
                 random_frame_sampling: bool = True,
                 frame_sample_window: int | None = 15,
                 sample_probs: dict | None = None,
                 polar_face_prob: float = 0.05,
                 video_prob=None,
                 spatial_ordered_prob: float = 0.9,
                 spatial_inner_ordered_prob: float = 1.0,
                 block_shuffle=None,
                 fix_interval_prob=None,
                 max_interval: int | None = None,
                 **kwargs):
        if group in ("cube", "face21"):
            group = f"{group}_{self._FACE_SIZE}"
        if group not in _GROUP_NAMES:
            raise ValueError(
                f"`group` must be one of {sorted(_GROUP_NAMES)}, got {group!r}"
            )
        self.ROOT = ROOT
        self.group = group
        self.min_frames_per_scene = int(min_frames_per_scene)
        self._max_open_files = int(max_open_files)
        # Stochastic per-sample frame budget. When both are set, each
        # ``_fetch_views`` call randomly picks ``n_frames_rand`` ∈
        # [min_frames, max_frames] (clamped by num_views // n_faces and the
        # actual frame count of the scene), and selects that many *distinct*
        # frames at random (each contributing all faces). Trailing slots up
        # to ``num_views`` are filled by repeating already-loaded views, so
        # downstream batching still sees a fixed-length tensor.
        self.min_frames = None if min_frames is None else int(min_frames)
        self.max_frames = None if max_frames is None else int(max_frames)
        self.random_frame_sampling = bool(random_frame_sampling)
        # Temporal neighbourhood for random frame sampling. When set (>0),
        # random sampling only draws the extra frames from
        # [center-window, center+window] around the seeded center frame (the
        # center frame itself is always included). None or <=0 falls back to
        # global (whole-trajectory) random sampling.
        self.frame_sample_window = (
            None if frame_sample_window is None or int(frame_sample_window) <= 0
            else int(frame_sample_window)
        )
        if (self.min_frames is None) ^ (self.max_frames is None):
            raise ValueError(
                "min_frames / max_frames must be set together (or both None)."
            )
        if (self.min_frames is not None and self.max_frames is not None
                and self.min_frames > self.max_frames):
            raise ValueError(
                f"min_frames ({self.min_frames}) must be <= max_frames "
                f"({self.max_frames})."
            )

        # Multi-mode sampling weights. Passed dict is normalized; unknown keys
        # are dropped, missing keys get weight 0. All-zero => fall back to
        # the class default. See _sample_temporal / _sample_spatial /
        # _sample_random for what each mode does.
        self.sample_probs = self._resolve_sample_probs(sample_probs)

        # Polar-face down-weighting. The two cube faces looking straight up
        # (sky) / down (ground) carry almost no useful geometry, so when a
        # sampler draws a SUBSET of faces we pick them at only ``polar_face_prob``
        # the rate of a side face (relative weight; side faces = 1.0). >=1.0 or
        # None disables it. Full-surround spatial draws (all n_faces of a frame)
        # deliberately keep up/down — that IS the panorama. Only applies to
        # cube groups (face21 icosahedral names carry no up/down → no-op).
        self.polar_face_prob = polar_face_prob

        # MultiViewDataset attributes
        self.video = True
        self.is_metric = True
        # Direct parent is MultiViewDataset — consume max_interval here and
        # fall back to the loader's original hard-coded 4 when yaml doesn't
        # override it (self.max_interval is read by _fetch_views).
        self.max_interval = 4 if max_interval is None else int(max_interval)
        # P(ordered) for the temporal mode; viewer reads via /load getattr. The
        # custom _sample_temporal honours this (shuffles its frames with prob
        # 1-video_prob). block_shuffle unused here (kept for a uniform viewer UI).
        self.video_prob = video_prob if video_prob is not None else 1.0
        self.block_shuffle = block_shuffle if block_shuffle is not None else -1
        self.fix_interval_prob = fix_interval_prob

        super().__init__(
            *args,
            split=split,
            spatial_ordered_prob=spatial_ordered_prob,
            spatial_inner_ordered_prob=spatial_inner_ordered_prob,
            **kwargs,
        )

        self._h5_cache: H5FileCache | None = None
        # Per-group scene metadata. Each available group (cube_*/face21_*) gets
        # its OWN set of the 8 index attributes below, because group changes the
        # whole scene index structure (n_faces/n_frames differ → different H5 row
        # math). _load_data fills this dict; _activate_group(g) copies one group's
        # metadata onto the live self.* attrs that _fetch_views reads. The viewer
        # switches groups per-request via temp_setattr(self, {"group": ...}); a
        # future training-time group MIX would add a `group_probs` param and pick
        # a group per-sample with the seeded rng inside _fetch_views (same shape
        # as sample_probs) — not implemented yet, but this is its extension point.
        self._group_meta: dict[str, dict] = {}
        self.available_groups: list[str] = []
        self._active_group: str | None = None
        self._load_data()

    # ------------------------------------------------------------------
    # Per-group scene metadata: the 8 attrs that fully describe the scene
    # index for one group. _activate_group swaps these; _capture_meta snapshots.
    # ------------------------------------------------------------------
    _META_FIELDS = (
        "scenes", "h5_files", "sceneids", "images", "start_img_ids",
        "scene_img_list", "scene_n_frames", "scene_n_faces", "scene_face_names",
    )

    def _capture_meta(self) -> dict:
        return {k: getattr(self, k) for k in self._META_FIELDS}

    def _activate_group(self, group: str):
        """Point the live self.* index attrs at `group`'s metadata (idempotent).

        Loads the group's metadata cache on first use (lazy): only ``self.group``
        is built eagerly in ``_load_data``; other discovered groups (used by the
        viewer's Pano-split dropdown) are built the first time they're activated.
        """
        if group == self._active_group:
            return
        if group not in self._group_meta:
            # Lazy build for a discovered-but-not-yet-loaded group.
            if group in self.available_groups:
                self._ensure_group_loaded(group)
            if group not in self._group_meta:
                raise RuntimeError(
                    f"[{self._LOG_TAG}] group {group!r} not available "
                    f"(have {self.available_groups})"
                )
        for k, v in self._group_meta[group].items():
            setattr(self, k, v)
        self._active_group = group

    # ------------------------------------------------------------------
    # Group discovery: list actually-present cube_*/face21_* subgroups by
    # peeking at the H5 top-level keys of the first readable file.
    # ------------------------------------------------------------------
    def _discover_groups(self) -> list[str]:
        for fn in sorted(os.listdir(self.ROOT)):
            if not fn.endswith(".h5") or fn.startswith((".", "_")):
                continue
            try:
                with h5py.File(osp.join(self.ROOT, fn), "r", locking=False) as hf:
                    found = [k for k in hf.keys()
                             if k in _GROUP_NAMES and isinstance(hf[k], h5py.Group)]
            except Exception:
                continue
            if found:
                # stable order: cube_* first, then face21_*, then any others
                def _rank(g):
                    return (0 if g.startswith("cube") else
                            1 if g.startswith("face21") else 2, g)
                return sorted(found, key=_rank)
        return [self.group]   # fallback: at least the requested group

    # ------------------------------------------------------------------
    # Metadata cache (one per group inside ROOT).
    # ------------------------------------------------------------------
    def _cache_path(self, group: str) -> str:
        # Embed the skip-set fingerprint so editing skip_scenes.json changes the
        # cache filename and forces a rebuild (otherwise a skipped scene silently
        # survives in a stale cache — _read_cache does no second skip filter).
        # Empty skip set -> _skip_cache_tag() == "" -> original name preserved.
        return osp.join(
            self.ROOT,
            f"_cached_metadata_{self._CACHE_PREFIX}{self._skip_cache_tag()}_{group}.h5")

    def _read_cache(self, cache_file: str):
        with h5py.File(cache_file, "r", locking=False) as hf:
            self.scenes = [
                s.decode("utf-8") if isinstance(s, bytes) else str(s)
                for s in hf["scenes"][:]
            ]
            self.h5_files = [
                s.decode("utf-8") if isinstance(s, bytes) else str(s)
                for s in hf["h5_files"][:]
            ]
            self.sceneids = hf["sceneids"][:].astype(np.int64)
            self.images = [
                s.decode("utf-8") if isinstance(s, bytes) else str(s)
                for s in hf["images"][:]
            ]
            self.start_img_ids = hf["start_img_ids"][:].astype(np.int64)
            self.scene_img_list = [
                np.asarray(x, dtype=np.int64) for x in hf["scene_img_list"]
            ]
            self.scene_n_frames = hf["scene_n_frames"][:].astype(np.int64).tolist()
            self.scene_n_faces = hf["scene_n_faces"][:].astype(np.int64).tolist()
            # face_names is per-scene list[list[str]]; serialize as JSON-of-lists
            import json as _json
            self.scene_face_names = [
                _json.loads(s.decode("utf-8") if isinstance(s, bytes) else str(s))
                for s in hf["scene_face_names"][:]
            ]

    def _write_cache(self, cache_file: str):
        import json as _json
        vlen_i64 = h5py.vlen_dtype(np.dtype("int64"))
        str_dt = h5py.string_dtype(encoding="utf-8")
        with h5py.File(cache_file, "w", locking=False) as hf:
            hf.create_dataset("scenes", data=np.array(self.scenes, dtype=object),
                              dtype=str_dt, compression="lzf", chunks=True)
            hf.create_dataset("h5_files", data=np.array(self.h5_files, dtype=object),
                              dtype=str_dt, compression="lzf", chunks=True)
            hf.create_dataset("sceneids", data=self.sceneids,
                              compression="lzf", chunks=True)
            hf.create_dataset("images", data=np.array(self.images, dtype=object),
                              dtype=str_dt, compression="lzf", chunks=True)
            hf.create_dataset("start_img_ids", data=self.start_img_ids,
                              compression="lzf", chunks=True)
            ds = hf.create_dataset("scene_img_list",
                                   (len(self.scene_img_list),), dtype=vlen_i64)
            for i, arr in enumerate(self.scene_img_list):
                ds[i] = arr
            hf.create_dataset(
                "scene_n_frames",
                data=np.asarray(self.scene_n_frames, dtype=np.int64),
                compression="lzf", chunks=True)
            hf.create_dataset(
                "scene_n_faces",
                data=np.asarray(self.scene_n_faces, dtype=np.int64),
                compression="lzf", chunks=True)
            face_name_jsons = [_json.dumps(x) for x in self.scene_face_names]
            hf.create_dataset(
                "scene_face_names",
                data=np.array(face_name_jsons, dtype=object),
                dtype=str_dt, compression="lzf", chunks=True)

    def _ensure_group_loaded(self, group: str) -> bool:
        """Build/read ONE group's metadata cache into ``self._group_meta[group]``.

        Idempotent (returns immediately if already loaded). Returns True on
        success, False if the group's cache could neither be read nor built.
        Fails loud on an EMPTY index (0 scenes): under an I/O storm the DDP
        cache-fallback can silently rebuild to 0 scenes (every H5 open in
        ``_scan_filesystem`` errors out and is dropped), which used to surface
        only much later as a cryptic ``no scenes loaded`` at fetch time. We
        raise here instead, with the rank + path, so the real cause is visible.
        """
        import functools
        if group in self._group_meta:
            return True
        cache_file = self._cache_path(group)
        try:
            load_or_build_cache(
                cache_file,
                self._read_cache,
                functools.partial(self._scan_filesystem, group),
                self._write_cache,
                name=f"{self._LOG_TAG}[{group}]",
            )
        except Exception as e:
            print(f"[{self._LOG_TAG}] group {group!r} unavailable: {e}")
            return False
        n = len(getattr(self, "start_img_ids", []))
        if n == 0:
            from worldmirror3.datasets.common.io_utils import get_rank
            # Distinguish the two zero-scene causes: a group that isn't in the
            # data at all (config error — e.g. group='cube_600' against packs
            # that only carry cube_720) vs. a transient I/O failure that dropped
            # every H5 during the scan. _discover_groups peeks the first file's
            # top-level keys, so it tells us which case this is.
            try:
                present = self._discover_groups()
            except Exception:
                present = []
            if group not in present:
                raise RuntimeError(
                    f"[{self._LOG_TAG}][Rank {get_rank()}] group {group!r} is NOT "
                    f"present in the H5 packs under ROOT={self.ROOT!r} "
                    f"(available groups: {present}). Fix the config's group= to "
                    f"one of those, or point ROOT at packs that contain "
                    f"{group!r}. A stale 0-scene cache at {cache_file!r} may also "
                    f"be masking this — delete it to force a clean rebuild."
                )
            raise RuntimeError(
                f"[{self._LOG_TAG}][Rank {get_rank()}] group {group!r} loaded 0 "
                f"scenes from ROOT={self.ROOT!r} (cache={cache_file!r}) even "
                f"though the group exists in the packs. This is almost always a "
                f"transient I/O failure during scan/cache-read (every H5 open "
                f"errored and was dropped) — retry, or delete a corrupt cache "
                f"file to force a clean rebuild."
            )
        # snapshot the just-populated self.* attrs into this group's slot
        self._group_meta[group] = self._capture_meta()
        return True

    def _load_data(self):
        # Only load metadata for the requested group on each training rank.
        groups = self._discover_groups()
        self.available_groups = list(dict.fromkeys([self.group] + list(groups)))
        self._active_group = None
        if not self._ensure_group_loaded(self.group):
            raise RuntimeError(
                f"[{self._LOG_TAG}] requested group {self.group!r} could not be "
                f"loaded from ROOT={self.ROOT!r}"
            )
        self._activate_group(self.group)

    # ------------------------------------------------------------------
    # Build metadata by opening each H5 and reading attrs.
    # Cheap: H5 attrs are right at the file header.
    # ------------------------------------------------------------------
    def _scan_filesystem(self, group: str):
        import json as _json
        t0 = time.time()
        if not osp.isdir(self.ROOT):
            raise FileNotFoundError(f"[{self._LOG_TAG}] ROOT not found: {self.ROOT}")

        h5_files_all = sorted(
            f for f in os.listdir(self.ROOT)
            if f.endswith(".h5") and not f.startswith((".", "_"))
        )

        scenes: List[str] = []        # "<scene>/<traj>"
        h5_files: List[str] = []      # basename only, joined to ROOT at runtime
        scene_img_list: list[list[int]] = []
        sceneids: list[int] = []
        images: list[str] = []        # rel label "<scene>/<traj>/f<frame>/<face_name>"
        start_img_ids: list[int] = []
        scene_n_frames: list[int] = []
        scene_n_faces: list[int] = []
        scene_face_names: list[list[str]] = []

        offset = 0
        j = 0
        n_dropped_no_group = 0
        n_dropped_too_short = 0
        n_dropped_open_err = 0
        n_dropped_skipped = 0

        for fn in h5_files_all:
            path = osp.join(self.ROOT, fn)
            try:
                with h5py.File(path, "r", locking=False) as hf:
                    scene_attr = hf.attrs.get("scene", None)
                    traj_attr = hf.attrs.get("traj", None)
                    if scene_attr is None or traj_attr is None:
                        # fall back to filename "<scene>__<traj>.h5"
                        stem = fn[:-3]
                        if "__" in stem:
                            scene_str, traj_str = stem.rsplit("__", 1)
                        else:
                            scene_str, traj_str = stem, "0"
                    else:
                        scene_str = scene_attr.decode("utf-8") if isinstance(scene_attr, bytes) else str(scene_attr)
                        traj_str = traj_attr.decode("utf-8") if isinstance(traj_attr, bytes) else str(traj_attr)
                    n_frames = int(hf.attrs.get("num_frames", 0))
                    if group not in hf:
                        n_dropped_no_group += 1
                        continue
                    grp = hf[group]
                    n_faces = int(grp.attrs.get("n_faces", 0))
                    if n_faces <= 0 or n_frames <= 0:
                        n_dropped_too_short += 1
                        continue
                    face_names = grp.attrs.get("face_names", None)
                    if face_names is not None:
                        if isinstance(face_names, bytes):
                            face_names = face_names.decode("utf-8")
                        try:
                            face_names = list(_json.loads(face_names))
                        except Exception:
                            face_names = [f"face_{i:02d}" for i in range(n_faces)]
                    else:
                        face_names = [f"face_{i:02d}" for i in range(n_faces)]
            except Exception as e:
                print(f"[{self._LOG_TAG}] open failed: {fn}: {e}")
                n_dropped_open_err += 1
                continue

            if n_frames < self.min_frames_per_scene:
                n_dropped_too_short += 1
                continue

            scene_traj = f"{scene_str}/{traj_str}"

            # Scene-level skip: drop scenes listed in skip_scenes.json BEFORE they
            # enter the index, so a broken scene is never sampled (and can't trigger
            # the cross-scene random-reindex fallback). Enforced at scan time; the
            # skip fingerprint in _cache_path() forces a rebuild when the set changes.
            if self._is_scene_skipped(scene_traj):
                n_dropped_skipped += 1
                continue

            num_views_in_file = n_faces * n_frames

            # Frame-major view-id space (for scene_img_list / start_img_ids /
            # the standard MultiViewDataset extractors).  We translate to
            # face-major H5 row indices later inside _fetch_views.
            ids = list(range(offset, offset + num_views_in_file))

            scenes.append(scene_traj)
            h5_files.append(fn)
            scene_img_list.append(ids)
            sceneids.extend([j] * num_views_in_file)
            scene_n_frames.append(int(n_frames))
            scene_n_faces.append(int(n_faces))
            scene_face_names.append(list(face_names))

            for f_idx in range(n_frames):
                # frame's start view id (its first face)
                start_img_ids.append(offset + f_idx * n_faces)
                for fc_idx in range(n_faces):
                    images.append(
                        f"{scene_traj}/f{f_idx:04d}/{face_names[fc_idx]}"
                    )

            offset += num_views_in_file
            j += 1

        self.scenes = scenes
        self.h5_files = h5_files
        self.scene_img_list = [np.asarray(x, dtype=np.int64) for x in scene_img_list]
        self.sceneids = np.asarray(sceneids, dtype=np.int64)
        self.images = images
        self.start_img_ids = np.asarray(start_img_ids, dtype=np.int64)
        self.scene_n_frames = scene_n_frames
        self.scene_n_faces = scene_n_faces
        self.scene_face_names = scene_face_names

        print(
            f"[{self._LOG_TAG}] scanned {len(h5_files_all)} files in "
            f"{time.time()-t0:.1f}s: kept {len(scenes)} (scene,traj) entries / "
            f"{len(images)} views (group={group}); "
            f"dropped {n_dropped_no_group} (no group), "
            f"{n_dropped_too_short} (too short), "
            f"{n_dropped_open_err} (open error), "
            f"{n_dropped_skipped} (skipped)"
        )

    # ------------------------------------------------------------------
    # Standard MultiViewDataset hooks
    # ------------------------------------------------------------------
    def __len__(self):
        # *10 mirrors the other multi-view loaders.
        return max(1, len(self.start_img_ids)) * 10

    def get_image_num(self):
        return len(self.images)

    # ------------------------------------------------------------------
    # H5 file open/cache helper
    # ------------------------------------------------------------------
    def _get_h5(self, path: str):
        if self._h5_cache is None:
            self._h5_cache = H5FileCache(max_open=self._max_open_files, libver="latest")
        return self._h5_cache.get(path)

    # ------------------------------------------------------------------
    # Sample-mode helpers. Each returns (list[(frame_idx, face_idx)], ordered_video).
    # H5 layout is face-major (`row_h5 = face_idx * n_frames + frame_idx`); the
    # decode loop below translates. Modes intentionally mirror the AD-style
    # `_sample_temporal / _sample_spatial / _sample_random` interface so viewer
    # / config can address them by the same keys.
    # ------------------------------------------------------------------
    @classmethod
    def _resolve_sample_probs(cls, sample_probs):
        if not sample_probs:
            return dict(cls._DEFAULT_SAMPLE_PROBS)
        allowed = set(cls._DEFAULT_SAMPLE_PROBS)
        cleaned = {k: float(v) for k, v in sample_probs.items()
                   if k in allowed and float(v) > 0}
        if not cleaned:
            return dict(cls._DEFAULT_SAMPLE_PROBS)
        s = sum(cleaned.values())
        return {k: v / s for k, v in cleaned.items()}

    @staticmethod
    def _pick_faces(n_faces, k, rng, face_w=None):
        """Pick ``k`` distinct face indices, weighted by ``face_w`` (or uniform).

        ``face_w`` (len == n_faces) down-weights polar up/down faces. When
        ``k >= n_faces`` all faces are returned (order shuffled by weight). The
        weights carry a tiny positive floor (see ``polar_face_weights``) so a
        without-replacement draw never runs out of positive-probability faces.
        """
        k = int(min(max(k, 0), n_faces))
        if k <= 0:
            return []
        if face_w is None:
            if k >= n_faces:
                idx = rng.permutation(n_faces)
            else:
                idx = rng.choice(n_faces, size=k, replace=False)
        else:
            p = np.asarray(face_w, dtype=np.float64)
            p = p / p.sum()
            # replace=False with p needs k <= (#positive p); the eps floor in
            # polar_face_weights guarantees all n_faces are positive.
            idx = rng.choice(n_faces, size=k, replace=False, p=p)
        return [int(x) for x in np.atleast_1d(idx)]

    def _sample_temporal(self, n_frames, n_faces, num_views, center_frame, rng,
                         face_w=None):
        """Single face, video sequence: 1 face × up to num_views frames.

        Picks one face (weighted so polar up/down faces are rarely chosen), then
        num_views distinct frames anchored at center_frame (falls back to
        spreading around center if the video is shorter than num_views).
        """
        face = self._pick_faces(n_faces, 1, rng, face_w)[0]
        n_take = min(num_views, n_frames)
        # Include center_frame, then random distinct extras.
        if n_take >= n_frames:
            frames = list(range(n_frames))
        else:
            other = [i for i in range(n_frames) if i != center_frame]
            rng.shuffle(other)
            frames = sorted([center_frame] + other[: n_take - 1])
        # Honour video_prob: with prob 1-video_prob emit an unordered (non-video)
        # group instead of the time-ordered sequence (single view-order knob).
        vp = getattr(self, "video_prob", 1.0)
        if vp < 1.0 and rng.random() >= vp:
            rng.shuffle(frames)
            return [(f, face) for f in frames], False
        return [(f, face) for f in frames], True

    def _sample_spatial(self, n_frames, n_faces, num_views, center_frame, rng,
                        face_w=None, face_names=None):
        """`k` frames × all faces, mirroring AD `_sample_spatial` semantics.

        AD-style: pick a small number of time points and cover ALL of the
        rig's cameras at each. Under Multi-Face Panorama's cubemap layout the "cameras"
        of one frame share a single center, so a batch that all lands on
        ONE frame gives no translation baseline. We therefore force k>=2
        whenever the trajectory has >=2 frames, capping faces-per-frame if
        num_views is small (e.g. num_views=8, n_faces=6 -> k=2, take 4 of
        6 faces per frame).

        Frames are drawn stochastically (mirrors DDAD's stride-with-anchor
        pattern): the anchor's center_frame is always included, remaining
        frames come from a shuffled trajectory-wide pool. If
        min_frames/max_frames are set, the frame count is drawn from that
        interval; otherwise it defaults to floor(num_views / n_faces).

        Polar (up/down) faces: a FULL-surround frame (faces_per_frame ==
        n_faces) keeps every face — that IS the panorama. Only when we take a
        face SUBSET per frame do we draw it via ``face_w`` so up/down are rare.
        """
        max_frames_by_views = max(1, num_views // n_faces)

        if self.min_frames is not None and self.max_frames is not None:
            lo = max(1, min(self.min_frames, max_frames_by_views, n_frames))
            hi = max(1, min(self.max_frames, max_frames_by_views, n_frames))
            if hi < lo:
                hi = lo
            try:
                n_frames_needed = int(rng.integers(lo, hi + 1))
            except AttributeError:
                n_frames_needed = int(rng.randint(lo, hi + 1))
        else:
            n_frames_needed = min(max_frames_by_views, n_frames)

        # Force >=2 frames when the trajectory allows -- otherwise "spatial"
        # collapses to a zero-baseline snapshot. Cap by num_views (need at
        # least 1 face per frame) and by n_frames.
        if n_frames >= 2:
            n_frames_needed = max(n_frames_needed, min(2, n_frames, num_views))
        # Short-scene camera-centre diversity: the frames ARE the distinct
        # camera positions (cube faces share a centre). When the trajectory has
        # <= num_views frames, USE THEM ALL (fewer faces each) so we cover every
        # real camera position instead of padding repeats -- this turns the
        # "6 cameras padded to 24" case into "6 cameras x 4 faces". Long scenes
        # (n_frames > num_views) keep the panoramic multi-face surround budget.
        if n_frames <= num_views:
            n_frames_needed = max(n_frames_needed, n_frames)
        # Faces-per-frame after ceil-distributing num_views across frames.
        faces_per_frame = max(1, -(-num_views // n_frames_needed))
        faces_per_frame = min(faces_per_frame, n_faces)

        # Pick frames -- anchor pinned, others random along the trajectory.
        if self.random_frame_sampling and n_frames_needed > 1 and n_frames > 1:
            # When ``frame_sample_window`` is set, restrict the candidate pool to
            # a temporal neighbourhood [center-w, center+w] around the center
            # frame so picked frames stay close in time; else global random.
            if self.frame_sample_window is not None:
                w = self.frame_sample_window
                lo_f = max(0, center_frame - w)
                hi_f = min(n_frames - 1, center_frame + w)
                other_pool = [i for i in range(lo_f, hi_f + 1) if i != center_frame]
            else:
                other_pool = [i for i in range(n_frames) if i != center_frame]
            try:
                rng.shuffle(other_pool)
            except Exception:
                other_pool = list(rng.permutation(other_pool))
            chosen_frames = sorted([center_frame] + other_pool[: n_frames_needed - 1])
        else:
            # Deterministic spread around center_frame (legacy path).
            if n_frames_needed > 1 and n_frames > 1:
                reach = max(center_frame, n_frames - 1 - center_frame)
                extra = n_frames_needed - 1
                half = (extra + 1) // 2
                adaptive_stride = max(1, reach // max(1, half))
                max_interval = min(int(self.max_interval), adaptive_stride)
                max_interval = max(1, max_interval)
            else:
                max_interval = max(1, int(self.max_interval))
            chosen_frames = [center_frame]
            step = 1
            while len(chosen_frames) < n_frames_needed:
                fwd = center_frame + step * max_interval
                bwd = center_frame - step * max_interval
                added = False
                if fwd < n_frames and fwd not in chosen_frames:
                    chosen_frames.append(fwd); added = True
                if len(chosen_frames) >= n_frames_needed:
                    break
                if bwd >= 0 and bwd not in chosen_frames:
                    chosen_frames.append(bwd); added = True
                if not added:
                    if max_interval > 1:
                        max_interval = max(1, max_interval - 1)
                        step = 0
                    else:
                        break
                step += 1
            chosen_frames.sort()

        # For each frame, pick faces_per_frame distinct faces. Full surround
        # (>= n_faces) keeps all faces incl. up/down; a subset uses face_w so
        # polar faces are rarely drawn.
        groups = []
        cube_face_order = (
            cube_streaming_face_indices(face_names)
            if n_faces == 6 else None
        )
        if cube_face_order == []:
            cube_face_order = list(range(n_faces))
        for f in chosen_frames:
            if faces_per_frame >= n_faces:
                face_set = (
                    list(cube_face_order)
                    if cube_face_order is not None
                    else list(range(n_faces))
                )
            else:
                face_set = self._pick_faces(n_faces, faces_per_frame, rng, face_w)
            group = []
            for fc in face_set:
                num_selected = sum(len(g) for g in groups) + len(group)
                if num_selected >= num_views:
                    break
                group.append((int(f), int(fc)))
            if group:
                groups.append(group)
            if sum(len(g) for g in groups) >= num_views:
                break
        pairs, _groups_ordered = self.order_spatial_groups(
            groups,
            rng,
            self.spatial_ordered_prob,
            getattr(self, "spatial_inner_ordered_prob", 1.0),
        )
        # ``is_video`` is consumed by ViewSamplingStrategy to select the
        # bounded pure-video source/target split. Spatial pano samples contain
        # multiple faces per timestamp, so they are not a single-camera video
        # even when their time-point groups remain ordered. Keep this False;
        # ``spatial_ordered_prob`` still controls the actual group ordering.
        return pairs, False

    def _sample_random(self, n_frames, n_faces, num_views, center_frame, rng,
                        face_w=None):
        """Unconstrained: num_views random (face, frame) pairs.

        Useful as an "everything mixes" regularizer. Anchor is not pinned.
        Frames are uniform; faces are drawn with ``face_w`` (with replacement)
        so polar up/down faces appear rarely.
        """
        if getattr(self, "_tiered_sampling_mode", None) is None:
            frames = rng.integers(0, n_frames, size=num_views)
            if face_w is None:
                faces = rng.integers(0, n_faces, size=num_views)
            else:
                probabilities = np.asarray(face_w, dtype=np.float64)
                probabilities /= probabilities.sum()
                faces = rng.choice(
                    n_faces,
                    size=num_views,
                    replace=True,
                    p=probabilities,
                )
            return [
                (int(frame), int(face))
                for frame, face in zip(frames, faces)
            ], False

        pairs_all = [
            (int(frame), int(face))
            for frame in range(n_frames)
            for face in range(n_faces)
        ]
        unique_n = min(num_views, len(pairs_all))
        if face_w is None:
            p = None
        else:
            face_p = np.asarray(face_w, dtype=np.float64)
            face_p = np.maximum(face_p, 1e-12)
            p = np.tile(face_p, n_frames)
            p = p / p.sum()
        chosen = rng.choice(
            len(pairs_all), size=unique_n, replace=False, p=p
        )
        pairs = [pairs_all[int(i)] for i in chosen]
        if unique_n < num_views:
            if getattr(self, "_strict_no_repeat", False):
                raise RuntimeError(
                    f"strict_n found only {unique_n} unique panorama views "
                    f"for N={num_views}"
                )
            pairs = unique_first_balanced_pad(pairs, num_views)
        return pairs, False

    # ------------------------------------------------------------------
    # Per-sample fetch — dispatches to a sample-mode helper (mixed/
    # temporal/spatial/random). H5 rows are face-major
    #   row_h5 = face_idx * N + frame_idx
    # whereas our public view-ids are frame-major
    #   vid_pub = frame_idx * num_faces + face_idx
    # The translation is done at access time below.
    # ------------------------------------------------------------------
    def _fetch_views(self, idx, resolution, rng, num_views, *args, **kwargs):
        # Point the scene-index attrs at the requested group. self.group may have
        # been swapped by the viewer via temp_setattr; this is idempotent when it
        # already matches the active group (the common single-group case).
        self._activate_group(self.group)
        idx = int(idx) // 10
        if len(self.start_img_ids) == 0:
            raise RuntimeError(f"[{self._LOG_TAG}] no scenes loaded.")
        idx = idx % len(self.start_img_ids)
        start_id = int(self.start_img_ids[idx])
        scene_id = int(self.sceneids[start_id])
        scene_view_ids = self.scene_img_list[scene_id]
        n_faces = int(self.scene_n_faces[scene_id])
        n_frames = int(self.scene_n_frames[scene_id])
        face_names = self.scene_face_names[scene_id]
        scene_traj = self.scenes[scene_id]
        h5_path = osp.join(self.ROOT, self.h5_files[scene_id])

        first_id_in_scene = int(scene_view_ids[0])
        center_frame = (start_id - first_id_in_scene) // n_faces
        assert 0 <= center_frame < n_frames, (start_id, first_id_in_scene, n_faces)

        # ─── Mode dispatch ────────────────────────────────────────────
        modes = list(self.sample_probs.keys())
        probs = np.array([self.sample_probs[m] for m in modes], dtype=np.float64)
        probs /= probs.sum()
        mode = modes[int(rng.choice(len(modes), p=probs))]

        # Per-face sampling weights: down-weight the polar (up/down) cube faces
        # so subset-face draws rarely land on sky/ground. face21 groups have no
        # up/down names → all-ones (no-op). Passed to the _sample_* helpers.
        face_w = polar_face_weights(face_names, self.polar_face_prob, n_faces)

        # Short-scene guard: temporal uses a SINGLE face over frames, so it can
        # only produce `n_frames` distinct camera centres. When the trajectory
        # is shorter than num_views the leftover slots become repeated views
        # (the "6 unique cameras padded to 24" case). Spatial/random draw across
        # the n_faces cube faces too, so they can fill num_views from far fewer
        # frames -> redirect short scenes there to maximise real coverage.
        if mode == "temporal" and n_frames < num_views:
            mode = "spatial"

        if mode == "temporal":
            chosen, ordered_video = self._sample_temporal(
                n_frames, n_faces, num_views, center_frame, rng, face_w=face_w)
        elif mode == "random":
            chosen, ordered_video = self._sample_random(
                n_frames, n_faces, num_views, center_frame, rng, face_w=face_w)
        else:
            # "spatial" (default) + any unknown key falls through here.
            chosen, ordered_video = self._sample_spatial(
                n_frames, n_faces, num_views, center_frame, rng,
                face_w=face_w, face_names=face_names)

        if len(chosen) >= num_views:
            chosen = chosen[:num_views]
        else:
            if not chosen:
                chosen = [(center_frame, fc) for fc in range(n_faces)]
            if getattr(self, "_strict_no_repeat", False):
                chosen, ordered_video = self._sample_random(
                    n_frames,
                    n_faces,
                    num_views,
                    center_frame,
                    rng,
                    face_w=face_w,
                )
            elif getattr(self, "_tiered_sampling_mode", None) is None:
                i = 0
                while len(chosen) < num_views:
                    chosen.append(chosen[i % len(chosen)])
                    i += 1
                ordered_video = False
            else:
                chosen = unique_first_balanced_pad(chosen, num_views)
                ordered_video = False

        # ─── Open H5 once, read everything ────────────────────────────
        f = self._get_h5(h5_path)
        if self.group not in f:
            raise RuntimeError(
                f"[{self._LOG_TAG}] group {self.group!r} missing in {h5_path}"
            )
        gp = f[self.group]
        reader = FrameReader(gp)
        K_ds = gp["intrinsics"]
        P_ds = gp["poses"]
        # Match the source's face-local origin before common view alignment.
        first_frame, first_face = chosen[0]
        origin = np.linalg.inv(P_ds[first_face * n_frames + first_frame].astype(np.float32))

        views = []
        for f_idx, fc_idx in chosen:
            row_h5 = fc_idx * n_frames + f_idx     # H5 is face-major
            face_stem = face_names[fc_idx]

            # RGB
            try:
                rgb_image, depthmap, normalmap = reader.read(row_h5)
            except CorruptRGB:
                # Should not happen — corrupt JPEG row.  Fail soft by
                # repeating the previous successful view if any.
                if views:
                    if getattr(self, "_strict_no_repeat", False):
                        raise RuntimeError(
                            f"strict_n failed to decode panorama row={row_h5} "
                            f"in {h5_path}"
                        )
                    views.append(copy_view(views[-1])); continue
                raise IOError(
                    f"[{self._LOG_TAG}] failed to decode rgb row={row_h5} "
                    f"in {h5_path}"
                )
            np.nan_to_num(depthmap, copy=False, posinf=0, neginf=0)
            K = K_ds[row_h5].astype(np.float32).copy()
            camera_pose = origin @ P_ds[row_h5].astype(np.float32)

            label_info = f"{scene_traj}/f{f_idx:04d}/{face_stem}"
            try:
                rgb_image, depthmap, K, normal = self._apply_crop_and_resize(
                    rgb_image, depthmap, K, resolution, rng=rng,
                    info=label_info, normalmap=normalmap,
                )
            except Exception as exc:  # skip bad view; balanced padding below
                if getattr(self, "_strict_no_repeat", False):
                    raise RuntimeError(
                        f"strict_n failed to process panorama view {label_info}"
                    ) from exc
                # Skip bad views — we'll pad later.
                continue

            views.append(dict(
                img=rgb_image,
                depthmap=depthmap.astype(np.float32),
                normals=normal,
                camera_poses=camera_pose,
                camera_intrs=K.astype(np.float32),
                dataset=self.DATASET_NAME,
                label=label_info,
                instance=f"{h5_path}::{face_stem}@f{f_idx:04d}",
                is_metric=self.is_metric,
                is_video=ordered_video,
                nvs_sample=False,
                scale_norm=True,
                cam_align=True,
            ))

        # Pad within the scene to maintain the requested view count.
        if len(views) < num_views:
            if not views:
                raise RuntimeError(
                    f"[{self._LOG_TAG}] all views failed for scene_id={scene_id} "
                    f"({scene_traj})"
                )
            if getattr(self, "_strict_no_repeat", False):
                raise RuntimeError(
                    f"strict_n loaded only {len(views)} panorama views "
                    f"for N={num_views}"
                )
            i = 0
            if getattr(self, "_tiered_sampling_mode", None) is None:
                while len(views) < num_views:
                    views.append(copy_view(views[i % len(views)]))
                    i += 1
            else:
                original = list(views)
                while len(views) < num_views:
                    views.append(copy_view(original[i % len(original)]))
                    i += 1
        elif len(views) > num_views:
            views = views[:num_views]

        assert len(views) == num_views, (len(views), num_views)
        return views

    def __del__(self):
        try:
            if getattr(self, "_h5_cache", None) is not None:
                self._h5_cache.close_all()
        except Exception:
            pass
