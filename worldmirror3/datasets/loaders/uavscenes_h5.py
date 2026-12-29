"""H5-backed UAVscenes multi-view loader.

Drop-in replacement for ``UAVscenes_Multi`` when
the dataset has been packed by
the native H5 packer.

Layout expected (one H5 per scene)::

    {ROOT}/{interval}_CAM_LIDAR/<scene>.h5
        attrs:
            dataset_name="uavscenes", format_version=...,
            scene_name=<str>, split=<"interval{1,5}_CAM_LIDAR">,
            num_frames=N,
            height_rgb=H, width_rgb=W,
            height_depth=H, width_depth=W,        # depth shape == rgb shape
            rgb_jpeg_quality=int,
            is_metric=True,
            edge_filter_applied=False,
            sky_sentinel="none",
            depth_unit="meter",
            invalid_sentinel="zero",
            depth_density="sparse",
            long_side_cap=2048,
            was_resized=bool,
            resize_scale=float,
            height_raw=int, width_raw=int
        datasets:
            frame_names         str[N]            image stem (timestamp)
            rgb                 vlen[uint8]       JPEG bytes (BGR-encoded)
            depth_clean         f16[N,H,W]        sparse LiDAR depth (m); 0 = no data
            intrinsics          f32[N,3,3]        rescaled to (H, W)
            poses               f32[N,4,4]        c2w (OpenCV)
            sparse_valid_count  i32[N]

Camera convention: OpenCV c2w (already converted at pack time).
Depth: metric metres (LiDAR projected) -> ``is_metric=True``.

Indexing is **scene-level**: ``__len__`` returns the number of scenes; each
``_fetch_views(idx, ...)`` opens a scene H5 and samples a clip via
``extract_view_sequence`` with ``video_prob=0.9, fix_interval_prob=0.6``,
exactly matching the original loader's randomness.
"""
from wm_common.utils.depth import depth_edge
import json
import os.path as osp

import h5py
import hdf5plugin  # noqa: F401  (registers Blosc2)
import numpy as np
from wm_common.data.storage.frames import CorruptRGB, FrameReader, read_sparse_frame


from worldmirror3.datasets.common.multiview_dataset import MultiViewDataset
from worldmirror3.datasets.common.io_utils import load_or_build_cache


# -----------------------------------------------------------------------------
# Per-worker LRU cache of open H5 file handles
# -----------------------------------------------------------------------------
from wm_common.data.storage.handles import H5FileCache
from worldmirror3.datasets.common.h5.views import copy_view as _copy_view
ALL_SCENES_INTERVAL1 = [
    "interval1_AMtown01",
    "interval1_AMtown02",
    "interval1_AMtown03",
    "interval1_AMvalley01",
    "interval1_AMvalley02",
    "interval1_AMvalley03",
    "interval1_HKairport01",
    "interval1_HKairport02",
    "interval1_HKairport03",
    "interval1_HKairport_GNSS01",
    "interval1_HKairport_GNSS02",
    "interval1_HKairport_GNSS03",
    "interval1_HKairport_GNSS_Evening",
    "interval1_HKisland01",
    "interval1_HKisland02",
    "interval1_HKisland03",
    "interval1_HKisland_GNSS01",
    "interval1_HKisland_GNSS02",
    "interval1_HKisland_GNSS03",
    "interval1_HKisland_GNSS_Evening",
]

ALL_SCENES_INTERVAL5 = [
    "interval5_AMtown02",
    "interval5_AMtown03",
    "interval5_AMvalley01",
    "interval5_AMvalley02",
    "interval5_AMvalley03",
    "interval5_HKairport01",
    "interval5_HKairport02",
    "interval5_HKairport03",
    "interval5_HKairport_GNSS01",
    "interval5_HKairport_GNSS02",
    "interval5_HKairport_GNSS03",
    "interval5_HKairport_GNSS_Evening",
    "interval5_HKisland_GNSS01",
    "interval5_HKisland_GNSS_Evening",
]

ALL_SCENES = ALL_SCENES_INTERVAL1 + ALL_SCENES_INTERVAL5


def _split_dir_of(scene_name: str) -> str:
    if scene_name.startswith("interval1_"):
        return "interval1_CAM_LIDAR"
    if scene_name.startswith("interval5_"):
        return "interval5_CAM_LIDAR"
    raise ValueError(f"Cannot determine split for scene '{scene_name}'")


# -----------------------------------------------------------------------------
class UAVscenes_H5_Multi(MultiViewDataset):
    """H5-backed UAVscenes loader.  Drop-in replacement for ``UAVscenes_Multi``.

    Parameters
    ----------
    ROOT : str
        H5 root.
    scenes : list[str] | None
        Which scenes to include.  ``None`` -> ``ALL_SCENES_INTERVAL5`` (the
        default, mirrors the original loader).  Pass ``ALL_SCENES_INTERVAL1``
        or ``ALL_SCENES`` to include interval-1 captures.

        Each subset gets its own JSON cache file:

        * interval-5 only -> ``cached_metadata_uavscenes_h5_interval5.json``
        * interval-1 only -> ``cached_metadata_uavscenes_h5_interval1.json``
        * both intervals  -> ``cached_metadata_uavscenes_h5_all.json``
        * custom list     -> ``cached_metadata_uavscenes_h5_custom.json``
    max_interval, nvs_sample, edge_mask_rtol :
        Same semantics as ``UAVscenes_Multi``.
    """

    def __init__(
        self,
        *args,
        ROOT: str,
        scenes=None,
        max_interval: int = 15,
        nvs_sample: bool = True,
        edge_mask_rtol: float = 0.0,
        video_prob=None,
        block_shuffle=None,
        fix_interval_prob=None,
        **kwargs,
    ):
        self.ROOT = ROOT
        self.scene_names = scenes if scenes is not None else ALL_SCENES_INTERVAL5
        self.max_interval = max_interval
        self.nvs_sample = nvs_sample
        self.edge_mask_rtol = float(edge_mask_rtol)
        self.is_metric = True   # LiDAR gives metric depth in metres
        # P(ordered/video sequence); viewer reads via /load getattr. Default 0.9.
        self.video_prob = video_prob if video_prob is not None else 0.9
        self.block_shuffle = block_shuffle if block_shuffle is not None else -1
        self.fix_interval_prob = fix_interval_prob if fix_interval_prob is not None else 0.6
        super().__init__(*args, **kwargs)

        self._load_metadata()
        self._h5_cache = None  # lazy init per worker

    # ── Metadata cache ───────────────────────────────────────────────────────
    @staticmethod
    def _cache_suffix(scene_names) -> str:
        has_i1 = any(s.startswith("interval1_") for s in scene_names)
        has_i5 = any(s.startswith("interval5_") for s in scene_names)
        if has_i1 and has_i5:
            return "all"
        if has_i5:
            return "interval5"
        if has_i1:
            return "interval1"
        return "custom"

    def _cache_path(self):
        suffix = self._cache_suffix(self.scene_names)
        return osp.join(self.ROOT,
                        f"cached_metadata_uavscenes_h5_{suffix}.json")

    def _load_metadata(self):
        cache_file = self._cache_path()

        def _load(path):
            with open(path, "r") as f:
                cached = json.load(f)
            if cached.get("version") != 1 or cached.get("root") != self.ROOT:
                raise ValueError("cache version/root mismatch")
            if not (set(cached["scenes"]).issubset(set(self.scene_names))
                    or set(cached["scenes"]) == set(self.scene_names)):
                raise ValueError("cache scenes mismatch")
            self.scenes = cached["scenes"]
            self.h5_paths = cached["h5_paths"]
            self.num_frames_list = cached["num_frames_list"]
            self.height_list = cached["height_list"]
            self.width_list = cached["width_list"]

        load_or_build_cache(
            cache_file,
            _load,
            self._scan_h5_root,
            self._save_cache,
            name="UAVscenes_H5",
        )

    def _scan_h5_root(self):
        """Open each <scene>.h5 once, read attrs only -- very fast."""
        scenes_out = []
        h5_paths = []
        num_frames_list = []
        height_list = []
        width_list = []

        cut_off = max(self.num_views, 2)

        for scene_name in self.scene_names:
            try:
                split = _split_dir_of(scene_name)
            except ValueError:
                print(f"[UAVscenes_H5] skip {scene_name}: unknown split")
                continue
            path = osp.join(self.ROOT, split, scene_name + ".h5")
            if not osp.isfile(path):
                print(f"[UAVscenes_H5] missing {path}, skip")
                continue
            try:
                with h5py.File(path, "r", locking=False) as f:
                    n = int(f.attrs.get("num_frames",
                                        f["intrinsics"].shape[0]))
                    H = int(f.attrs.get("height_rgb",
                                        f["depth_clean"].shape[1]))
                    W = int(f.attrs.get("width_rgb",
                                        f["depth_clean"].shape[2]))
            except Exception as e:
                print(f"[UAVscenes_H5] skip {path}: {e}")
                continue

            if n < cut_off:
                print(f"[UAVscenes_H5] skip {scene_name}: only {n} frames")
                continue

            scenes_out.append(scene_name)
            h5_paths.append(path)
            num_frames_list.append(int(n))
            height_list.append(int(H))
            width_list.append(int(W))

        self.scenes = scenes_out
        self.h5_paths = h5_paths
        self.num_frames_list = num_frames_list
        self.height_list = height_list
        self.width_list = width_list

    def _save_cache(self, tmp_path):
        data = {
            "version": 1,
            "root": self.ROOT,
            "scenes": self.scenes,
            "h5_paths": self.h5_paths,
            "num_frames_list": [int(n) for n in self.num_frames_list],
            "height_list": [int(h) for h in self.height_list],
            "width_list": [int(w) for w in self.width_list],
        }
        with open(tmp_path, "w") as f:
            json.dump(data, f, separators=(",", ":"))

    # ── Dataset interface ────────────────────────────────────────────────────
    def __len__(self):
        return len(self.scenes)

    def get_image_num(self):
        return int(sum(self.num_frames_list))

    # ── Runtime helpers ──────────────────────────────────────────────────────
    def _get_h5(self, path):
        if self._h5_cache is None:
            self._h5_cache = H5FileCache(max_open=8, libver="latest", swmr=False)
        return self._h5_cache.get(path)

    # ── View fetching ────────────────────────────────────────────────────────
    def _fetch_views(self, idx, resolution, rng, num_views, attempts=0):
        scene_name = self.scenes[idx]
        h5_path = self.h5_paths[idx]
        n = int(self.num_frames_list[idx])

        # Pick a random starting frame within this scene
        fi_start = int(rng.integers(0, n))
        all_ids = list(range(n))
        pos, is_video = self.extract_view_sequence(
            num_views,
            fi_start,
            all_ids,
            rng,
            min_interval=1,
            max_interval=self.max_interval,
            video_prob=self.video_prob,
            fix_interval_prob=self.fix_interval_prob,
            block_shuffle=self.resolve_block_shuffle(self.block_shuffle),
        )
        chosen = [all_ids[p] for p in pos]

        try:
            f = self._get_h5(h5_path)
            reader = FrameReader(
                f, depth="depth_clean" in f,
                normals=getattr(self, "normal_enhancement", False), normal_key="normal", align=True,
            )
            K_ds = f["intrinsics"]
            P_ds = f["poses"]
            frame_names_ds = f.get("frame_names")
        except Exception:
            if attempts < 5:
                new_idx = int(rng.integers(0, len(self)))
                return self._fetch_views(new_idx, resolution, rng, num_views,
                                         attempts + 1)
            return []

        # Always load depth for pointcloud-based scale normalization: the
        # pose-only flag only decides whether geometry losses consume it
        # downstream, but norm_factor needs the points to stay stable.
        has_depth = reader.depth is not None

        views = []
        for fi in chosen:
            fi = int(fi)
            try:
                rgb, depthmap, normal_in = read_sparse_frame(reader, fi)
            except CorruptRGB:
                break

            # NOTE: For LiDAR-driven sparse depth, edge_mask_rtol must stay 0.
            # `depth_edge` would treat every isolated valid pixel surrounded by
            # zeros as an "edge" and erase nearly all points.
            if self.edge_mask_rtol > 0 and depthmap.any():
                edge_mask = depth_edge(
                    depthmap, rtol=self.edge_mask_rtol
                )
                depthmap[edge_mask] = 0.0

            intrinsics = K_ds[fi].astype(np.float32).copy()
            camera_pose = P_ds[fi].astype(np.float32).copy()

            try:
                rgb_r, depthmap_resized, intrinsics_resized, normal = \
                    self._apply_crop_and_resize(
                        rgb, depthmap, intrinsics, resolution,
                        rng=rng, info=fi, normalmap=normal_in,
                    )
            except Exception:  # skip bad view (bad intrinsics/decode/shape); padded later
                break

            if not np.isfinite(camera_pose).all():
                break

            # Reconstruct frame name for instance/label
            if frame_names_ds is not None:
                try:
                    fn = frame_names_ds[fi]
                    fn = fn.decode("utf-8") if isinstance(fn, bytes) else str(fn)
                except Exception:
                    fn = f"frame_{fi:06d}"
            else:
                fn = f"frame_{fi:06d}"

            views.append(dict(
                img=rgb_r,
                depthmap=depthmap_resized.astype(np.float32),
                normals=normal,
                camera_poses=camera_pose,
                camera_intrs=intrinsics_resized,
                dataset="uavscenes",
                label=scene_name,
                instance=f"{h5_path}::{fn}",
                is_metric=self.is_metric and has_depth,
                is_video=is_video,
                nvs_sample=self.nvs_sample,
                scale_norm=has_depth,
                cam_align=True,
            ))

        if len(views) != num_views:
            # Pad within this scene; re-fetch (same then random) only when empty.
            if views:
                while len(views) < num_views:
                    views.append(_copy_view(views[int(rng.integers(0, len(views)))]))
                return views
            if attempts >= 5:
                raise RuntimeError(f"No usable views in {type(self).__name__} at index {idx}")
            return self._fetch_views(idx, resolution, rng, num_views,
                                     attempts + 1)

        return views

    def __del__(self):
        try:
            if getattr(self, "_h5_cache", None) is not None:
                self._h5_cache.close_all()
        except Exception:
            pass
