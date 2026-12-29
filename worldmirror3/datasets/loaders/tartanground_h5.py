"""H5-backed TartanGround multi-view loader.

Drop-in MultiViewDataset for TartanGround packed by
the native H5 packer.

Layout: ONE H5 per trajectory at {ROOT}/{Env}/{Data_omni|Data_diff}/{Pxxxx}.h5.
Inside, view ``vi = dir_idx * num_time + frame_idx`` (direction-major blocks) for
the 6 lcam cube directions [front,back,left,right,top,bottom]. All 6 directions
SHARE the camera centre per frame; the whole trajectory is ONE shared world
frame -> multi-view geometry works directly. Schema (h5_common, format_version=1):
    attrs: num_frames(=V=6*N), height, width, num_directions(6), num_time(N),
           directions, dataset_name="TartanGround", normal_source="depth2normal",
           normal_encoding="uint8", is_metric=1, depth_type="zbuffer"
    rgb        vlen[uint8]     JPEG-95
    depth      float16 [V,H,W] metres, sky=-1, invalid=0
    normal     uint8   [V,H,W,3] surface normal (decode -> [-1,1])
    intrinsics float32 [V,3,3]  (pinhole fov90, fx=fy=cx=cy=320)
    poses      float32 [V,4,4]  c2w OpenCV (NED->cam verified by reprojection)
    cam_dir    int32   [V]      direction index 0..5
    frame_idx  int32   [V]      time index 0..N-1

Granularity: ONE MultiViewDataset "scene" == ONE trajectory (whole H5). A sampled
group of ``num_views`` can span directions (the cube) and time, mirroring
KITScenes_Multi. Three sampling modes (temporal / spatial / random) honour
``max_interval`` as the frame stride.
"""
import os
import os.path as osp
import pickle
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import hdf5plugin  # noqa: F401  (registers Blosc2 BEFORE h5py reads)
import numpy as np
from wm_common.data.storage.frames import FrameReader

from worldmirror3.datasets.common.multiview_dataset import MultiViewDataset
from worldmirror3.datasets.common.h5.views import copy_view, polar_face_weights
from worldmirror3.datasets.common.h5.scene_capacity import (
    unique_first_balanced_pad,
)


def _read_h5_attrs(h5path):
    try:
        import hdf5plugin as _hp  # noqa: F401
        import h5py as _h5
        with _h5.File(h5path, "r", locking=False) as f:
            V = int(f.attrs["num_frames"])
            ndir = int(f.attrs.get("num_directions", 6))
            ntime = int(f.attrs.get("num_time", V // max(ndir, 1)))
            scene_rel = f.attrs.get("scene_rel", osp.basename(h5path)[:-3])
        return h5path, scene_rel, V, ndir, ntime
    except Exception as e:
        print(f"[TartanGround] skip {osp.basename(h5path)}: {e}")
        return None


from wm_common.data.storage.handles import H5FileCache


class TartanGround_H5_Multi(MultiViewDataset):
    """TartanGround, backed by per-trajectory HDF5 (lcam 6-dir cube)."""

    CACHE_VERSION = 1
    _DEFAULT_SAMPLE_PROBS = {"random": 0.4, "temporal": 0.4, "spatial": 0.2}
    _DEFAULT_VIDEO_PROB = 1.0
    # lcam cube direction order written by the packer (dir_idx 0..5). Indices
    # 4 (top=sky) / 5 (bottom=ground) are the polar directions to down-weight.
    _DIRECTION_NAMES = ("front", "back", "left", "right", "top", "bottom")

    def __init__(self, ROOT, *args, video=True, max_interval=10, nvs_sample=True,
                 sample_probs=None, scan_workers=32, min_frames=None,
                 video_prob=None, block_shuffle=None, fix_interval_prob=None,
                 polar_face_prob=0.05,
                 **kwargs):
        self.ROOT = ROOT
        self.video = video
        self.is_metric = True
        self.max_interval = max_interval
        self.nvs_sample = nvs_sample
        self.sample_probs = dict(sample_probs) if sample_probs else dict(self._DEFAULT_SAMPLE_PROBS)
        self.video_prob = video_prob if video_prob is not None else self._DEFAULT_VIDEO_PROB
        self.block_shuffle = block_shuffle if block_shuffle is not None else -1
        self.fix_interval_prob = fix_interval_prob if fix_interval_prob is not None else 0.7
        # Down-weight the two polar cube directions (top=sky / bottom=ground)
        # when a sampler draws a SUBSET of directions; see polar_face_weights.
        # Full-surround spatial frames keep all 6. >=1.0/None disables it.
        self.polar_face_prob = polar_face_prob
        self.scan_workers = scan_workers
        self._min_frames = min_frames
        self._h5_cache = None
        super().__init__(*args, **kwargs)
        self._load_data()

    # ------------------------------------------------------------------ meta
    def _cache_path(self):
        return osp.join(
            self.ROOT,
            f"cached_metadata_tartanground_h5_v{self.CACHE_VERSION}_{self.num_views}views.pkl",
        )

    def _scan_h5_files(self):
        out = []
        root_abs = osp.abspath(self.ROOT)
        for dirpath, _, filenames in os.walk(root_abs):
            for fn in filenames:
                if fn.endswith(".h5"):
                    out.append(osp.join(dirpath, fn))
        out.sort()
        return out

    def _load_data(self):
        cache_file = self._cache_path()
        if osp.exists(cache_file):
            print(f"[TartanGround] loading cached metadata: {cache_file}")
            try:
                with open(cache_file, "rb") as f:
                    d = pickle.load(f)
                self.scenes = d["scenes"]
                self.scene_h5 = d["scene_h5"]
                self.scene_ndir = d["scene_ndir"]
                self.scene_ntime = d["scene_ntime"]
                self.scene_img_list = d["scene_img_list"]
                self.sceneids = d["sceneids"]
                self.start_img_ids = d["start_img_ids"]
                return
            except Exception as e:
                print(f"[TartanGround] cache load failed: {e}; rebuild")

        h5_paths = self._scan_h5_files()
        if not h5_paths:
            raise FileNotFoundError(f"No .h5 files under {self.ROOT}")

        min_frames = self._min_frames if self._min_frames is not None else (
            max(self.num_views // 3, 3) if self.allow_repeat else self.num_views
        )

        t0 = time.time()
        print(f"[TartanGround] scanning {len(h5_paths)} H5 (workers={self.scan_workers})...")
        raw = {}
        with ThreadPoolExecutor(max_workers=self.scan_workers) as ex:
            futs = {ex.submit(_read_h5_attrs, p): p for p in h5_paths}
            for fut in as_completed(futs):
                r = fut.result()
                if r is not None:
                    raw[r[0]] = r[1:]
        print(f"[TartanGround] scan done in {time.time()-t0:.1f}s "
              f"({len(raw)}/{len(h5_paths)} readable)")

        scenes, scene_h5, scene_ndir, scene_ntime = [], [], [], []
        scene_img_list, sceneids = [], []
        offset = 0
        for h5path in h5_paths:           # sorted order -> deterministic
            if h5path not in raw:
                continue
            scene_rel, V, ndir, ntime = raw[h5path]
            if V < min_frames:
                continue
            j = len(scenes)
            scenes.append(scene_rel)
            scene_h5.append(h5path)
            scene_ndir.append(ndir)
            scene_ntime.append(ntime)
            scene_img_list.append(np.arange(offset, offset + V, dtype=np.int64))
            sceneids.extend([j] * V)
            offset += V

        self.scenes = scenes
        self.scene_h5 = scene_h5
        self.scene_ndir = scene_ndir
        self.scene_ntime = scene_ntime
        self.scene_img_list = scene_img_list
        self.sceneids = np.array(sceneids, dtype=np.int64)
        self.start_img_ids = np.arange(offset, dtype=np.int64)
        print(f"[TartanGround] {len(self.scenes)} trajectories, {offset} total views")

        try:
            tmp = cache_file + f".tmp.{os.getpid()}"
            with open(tmp, "wb") as f:
                pickle.dump(dict(
                    scenes=self.scenes, scene_h5=self.scene_h5,
                    scene_ndir=self.scene_ndir, scene_ntime=self.scene_ntime,
                    scene_img_list=self.scene_img_list, sceneids=self.sceneids,
                    start_img_ids=self.start_img_ids,
                ), f)
            os.replace(tmp, cache_file)
        except Exception as e:
            print(f"[TartanGround] cache write failed: {e}")

    # ------------------------------------------------------------------ proto
    def __len__(self):
        return len(self.start_img_ids)

    def get_image_num(self):
        return int(sum(d * t for d, t in zip(self.scene_ndir, self.scene_ntime)))

    def get_stats(self):
        return f"{len(self)} groups over {len(self.scenes)} trajectories"

    def _get_h5(self, path):
        if self._h5_cache is None:
            self._h5_cache = H5FileCache(max_open=8)
        return self._h5_cache.get(path)

    # ------------------------------------------------------------------ sampling
    # local view index vi = dir_idx * ntime + frame_idx  (matches packer layout)
    def _dir_weights(self, ndir):
        """Per-direction weights that down-weight polar top/bottom directions."""
        names = self._DIRECTION_NAMES[:ndir] if ndir <= len(self._DIRECTION_NAMES) \
            else list(self._DIRECTION_NAMES) + ["?"] * (ndir - len(self._DIRECTION_NAMES))
        return polar_face_weights(names, self.polar_face_prob, ndir)

    def _pick_dirs(self, ndir, k, rng):
        """Pick ``k`` distinct direction indices, weighted (polar down-weighted).

        ``k >= ndir`` returns a weighted permutation of all directions. The eps
        floor in ``polar_face_weights`` keeps every direction positive so a
        without-replacement draw never runs short.
        """
        k = int(min(max(k, 0), ndir))
        if k <= 0:
            return []
        w = self._dir_weights(ndir)
        if self.polar_face_prob is None or self.polar_face_prob >= 1.0:
            return list(rng.permutation(ndir))[:k] if k < ndir else list(rng.permutation(ndir))
        p = np.asarray(w, dtype=np.float64)
        p = p / p.sum()
        idx = rng.choice(ndir, size=k, replace=False, p=p)
        return [int(x) for x in np.atleast_1d(idx)]

    def _sample_temporal(self, ndir, ntime, num_views, rng):
        """One direction (polar-down-weighted), time-ordered frames."""
        di = self._pick_dirs(ndir, 1, rng)[0]
        frame_ids = list(range(ntime))
        ref = int(rng.integers(max(1, ntime - num_views + 1)))
        pos, ordered_video = self.extract_view_sequence(
            num_views, ref, frame_ids, rng,
            max_interval=self.max_interval, video_prob=self.video_prob,
            fix_interval_prob=self.fix_interval_prob,
            block_shuffle=self.resolve_block_shuffle(self.block_shuffle),
        )
        return [di * ntime + int(frame_ids[p]) for p in pos], ordered_video

    def _sample_spatial(self, ndir, ntime, num_views, rng):
        """Multi-frame spatial: take ALL directions of a frame; one fixed
        random interval is shared by all time points in the sample.

        A frame that fits all ``ndir`` directions keeps top/bottom (that's the
        full cube surround); when only a subset fits, draw it polar-down-weighted.
        """
        k = max(1, -(-num_views // ndir))             # ceil
        stride = self.sample_fixed_interval(
            rng, self.max_interval, ntime, k - 1)
        if k > 1:
            span = (k - 1) * stride
            if span > ntime - 1:
                stride = max(1, (ntime - 1) // (k - 1))
                span = (k - 1) * stride
            max_start = max(0, ntime - 1 - span)
        else:
            max_start = ntime - 1
        f0 = int(rng.integers(max_start + 1))
        frames = [min(ntime - 1, f0 + i * stride) for i in range(k)]
        groups = []
        for fi in frames:
            num_selected = sum(len(group) for group in groups)
            remaining = num_views - num_selected
            if remaining <= 0:
                break
            if ndir <= remaining:
                take = list(rng.permutation(ndir))          # full surround: keep all
            else:
                take = self._pick_dirs(ndir, remaining, rng)  # subset: down-weight polar
            groups.append([
                int(di) * ntime + int(fi) for di in take
            ])
        vis, _ = self.order_spatial_groups(
            groups, rng, self.spatial_ordered_prob
        )
        return vis, False

    def _sample_random(self, ndir, ntime, num_views, rng):
        """Random over the direction x strided-frame grid (polar-down-weighted)."""
        stride = max(1, min(int(self.max_interval), ntime))
        phase = int(rng.integers(stride))
        grid = list(range(phase, ntime, stride)) or [0]
        if getattr(self, "_tiered_sampling_mode", None) is None:
            if self.polar_face_prob is None or self.polar_face_prob >= 1.0:
                candidates = np.array(
                    [
                        di * ntime + fi
                        for fi in grid
                        for di in range(ndir)
                    ],
                    dtype=np.int64,
                )
                chosen = rng.choice(
                    candidates,
                    size=num_views,
                    replace=len(candidates) < num_views,
                )
                return [int(x) for x in chosen], False
            weights = np.asarray(
                self._dir_weights(ndir), dtype=np.float64
            )
            weights /= weights.sum()
            grid_array = np.asarray(grid, dtype=np.int64)
            frames = grid_array[
                rng.integers(0, len(grid_array), size=num_views)
            ]
            directions = rng.choice(
                ndir, size=num_views, replace=True, p=weights
            )
            return [
                int(di) * ntime + int(fi)
                for di, fi in zip(directions, frames)
            ], False

        cand = np.array(
            [di * ntime + fi for fi in grid for di in range(ndir)],
            dtype=np.int64,
        )
        if getattr(self, "_strict_no_repeat", False) and len(cand) < num_views:
            grid = list(range(ntime))
            cand = np.array(
                [di * ntime + fi for fi in grid for di in range(ndir)],
                dtype=np.int64,
            )
        if self.polar_face_prob is None or self.polar_face_prob >= 1.0:
            p = None
        else:
            direction_weights = np.asarray(
                self._dir_weights(ndir), dtype=np.float64
            )
            # Candidate order is frame-major, direction-minor.
            p = np.tile(direction_weights, len(grid))
            p = p / p.sum()
        unique_n = min(num_views, len(cand))
        chosen = rng.choice(cand, size=unique_n, replace=False, p=p).tolist()
        if unique_n < num_views:
            if getattr(self, "_strict_no_repeat", False):
                raise RuntimeError(
                    f"strict_n found only {unique_n} unique TartanGround "
                    f"views for N={num_views}"
                )
            chosen = unique_first_balanced_pad(chosen, num_views)
        return [int(x) for x in chosen], False

    def _fetch_views(self, idx, resolution, rng, num_views):
        start_id = int(self.start_img_ids[idx])
        scene_id = int(self.sceneids[start_id])
        ndir = self.scene_ndir[scene_id]
        ntime = self.scene_ntime[scene_id]
        h5path = self.scene_h5[scene_id]
        f = self._get_h5(h5path)
        label = self.scenes[scene_id]

        modes = list(self.sample_probs.keys())
        probs = np.array([self.sample_probs[m] for m in modes], dtype=np.float64)
        probs /= probs.sum()
        mode = modes[int(rng.choice(len(modes), p=probs))]
        if (
            mode == "temporal"
            and getattr(self, "_strict_no_repeat", False)
            and ntime < num_views
        ):
            mode = "spatial"
        if mode == "temporal":
            vis, ordered_video = self._sample_temporal(ndir, ntime, num_views, rng)
        elif mode == "spatial":
            vis, ordered_video = self._sample_spatial(ndir, ntime, num_views, rng)
        else:
            vis, ordered_video = self._sample_random(ndir, ntime, num_views, rng)
        if (
            getattr(self, "_strict_no_repeat", False)
            and len(set(vis)) < num_views
        ):
            vis = self.sample_unique_first(
                range(ndir * ntime),
                num_views,
                rng,
                label="TartanGround scene views",
            )
            ordered_video = False

        reader = FrameReader(f)
        K_ds = f["intrinsics"]
        P_ds = f["poses"]

        views = []
        for vi in vis:
            image, depth, normal = reader.read(vi)
            np.nan_to_num(depth, copy=False, posinf=0, neginf=0)
            intrinsics = K_ds[vi].astype(np.float32).copy()
            camera_pose = P_ds[vi].astype(np.float32).copy()
            try:
                image, depth, intrinsics, normal = self._apply_crop_and_resize(
                    image, depth, intrinsics, resolution, rng=rng,
                    info=(label, int(vi)), normalmap=normal,
                )
            except Exception as exc:  # skip bad view; balanced padding below
                if getattr(self, "_strict_no_repeat", False):
                    raise RuntimeError(
                        f"strict_n failed to load unique TartanGround view "
                        f"{label}/{int(vi)}"
                    ) from exc
                continue
            views.append(dict(
                img=image, depthmap=depth, normals=normal,
                camera_poses=camera_pose, camera_intrs=intrinsics,
                dataset="TartanGround", label=label,
                instance=f"{label}/{int(vi)}",
                is_metric=self.is_metric, is_video=ordered_video,
                nvs_sample=self.nvs_sample, scale_norm=True, cam_align=True,
            ))
        if len(views) < num_views:
            if getattr(self, "_strict_no_repeat", False):
                raise RuntimeError(
                    f"strict_n loaded only {len(views)} TartanGround views "
                    f"for N={num_views}"
                )
            if getattr(self, "_tiered_sampling_mode", None) is None:
                while views and len(views) < num_views:
                    views.append(copy_view(views[-1]))
            else:
                original = list(views)
                i = 0
                while original and len(views) < num_views:
                    views.append(copy_view(original[i % len(original)]))
                    i += 1
        return views

    def __del__(self):
        try:
            if getattr(self, "_h5_cache", None) is not None:
                for fh in self._h5_cache.cache.values():
                    try:
                        fh.close()
                    except Exception:
                        pass
        except Exception:
            pass
