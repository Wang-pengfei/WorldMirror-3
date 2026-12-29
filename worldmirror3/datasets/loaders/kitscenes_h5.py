from wm_common.data.storage.frames import clean_depth
import os
import os.path as osp
import json
import pickle
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

import hdf5plugin  # noqa: F401  (must precede h5py for Blosc2 reads)

from worldmirror3.datasets.common.multiview_dataset import MultiViewDataset
from worldmirror3.datasets.common.h5.views import copy_view
from wm_common.data.storage.frames import CorruptRGB, FrameReader


def _read_h5_meta(args):
    """Read per-camera metadata from one per-camera-dense H5 (thread pool).

    Returns (h5path, scene_id, used_ci, cam_nrows, cam_frameidx, cam_hw) or None.
      used_ci     : list[int] camera indices (into camera_names) with data
      cam_nrows   : {ci: n_rows}
      cam_frameidx: {ci: np.int32[n]}  (source frame number per row)
      cam_hw      : {ci: (H, W)}
    """
    h5path, cameras_filter = args
    try:
        import hdf5plugin as _hdf5plugin  # noqa: F401
        import h5py as _h5py
        with _h5py.File(h5path, "r", locking=False) as f:
            all_cams = json.loads(f.attrs["camera_names"])
            scene_id = f.attrs.get("scene_id", osp.basename(h5path)[:-3])
            used_ci, cam_nrows, cam_frameidx, cam_hw = [], {}, {}, {}
            for ci, cam in enumerate(all_cams):
                gk = f"cam{ci}"
                if gk not in f:
                    continue
                if cameras_filter is not None and cam not in cameras_filter:
                    continue
                g = f[gk]
                n = int(g["frame_idx"].shape[0])
                if n == 0:
                    continue
                used_ci.append(ci)
                cam_nrows[ci] = n
                cam_frameidx[ci] = g["frame_idx"][:].astype(np.int32)
                cam_hw[ci] = (int(g.attrs["height"]), int(g.attrs["width"]))
        if not used_ci:
            return None
        return h5path, scene_id, used_ci, cam_nrows, cam_frameidx, cam_hw
    except Exception as e:
        print(f"[KITScenes_H5] skip {osp.basename(h5path)}: {e}")
        return None


from wm_common.data.storage.handles import H5FileCache


class KITScenes_H5_Multi(MultiViewDataset):
    """KITScenes-Multimodal, FINAL per-camera-dense HDF5 layout (kitscenes_h5).

    One H5 per driving scene holds ALL cameras x frames, grouped by camera:
    ``cam{ci}/`` with dense (Blosc2) ``infinidepth_depth`` [n,Hc,Wc] f16 +
    ``moge_normal`` [n,Hc,Wc,3] uint8, plus JPEG-vlen ``rgb`` and sparse LiDAR
    ``depth_idx``/``depth_val`` + per-row ``frame_idx``/``intrinsics``/``poses``.
    Each camera is internally uniform-resolution (so dense + Blosc2 works), but
    resolution VARIES across cameras -- hence per-camera groups rather than one
    flat dense array (see pack_kitscenes_h5.py header for the layout rationale).

    Depth: dense ``infinidepth_depth`` when ``depth_enhancement`` (default True),
    else the raw sparse LiDAR (idx+z rebuilt to Hc x Wc). Normal: MoGe pseudo
    normal (uint8) when ``normal_enhancement`` (default True) and present; this is
    an ENHANCED normal so the viewer badges it via the (norm>0) enhanced mask.

    Sampling modes (per __getitem__ via ``sample_probs``); all multi-frame,
    honouring ``max_interval`` as the row/frame stride:
      * 'temporal' : all views from ONE random camera, time-ordered rows.
      * 'spatial'  : take ALL cameras at a shared source frame (matched by
        frame_idx); draw one fixed interval in [1,max_interval] per sample.
      * 'random'   : random (camera, row) pairs on a strided row grid.
      Default probs = {'random':0.2, 'temporal':0.4, 'spatial':0.4}.
    """

    CACHE_VERSION = 1

    # Subclasses (e.g. KITTI360) reuse this whole loader but tag their data /
    # cache differently. DATASET_NAME goes on each emitted view; _CACHE_TAG names
    # the metadata pickle so sibling loaders don't collide on one cache file.
    DATASET_NAME = "KITScenes"
    # Do not reuse metadata built before the packaged split lists were found.
    _CACHE_TAG = "kitscenes_h5_split"

    # Online depth edge-filter strength (depth_edge rtol) applied in
    # _clean_depth to drop flying points at depth discontinuities. Default 0.05
    # for all H5 loaders sharing this class; a subclass can override (0 disables).
    _EDGE_RTOL = 0.05

    # Far-depth clamp (metres) applied in _clean_depth: zero depth beyond the
    # dataset's LiDAR reach (infinidepth extrapolates past its distillation range).
    # kitscenes uses 7 fused LiDARs reaching ~150m; subclasses override (kitti360
    # 80m; behavior1k 0 = disabled). 0 disables the clamp.
    _FAR_CLAMP_M = 150.0

    _SPLIT_POOLS = {
        "train": ["train", "validation", "test", "overlap_train_val"],
        "test": ["test-e2e"],
    }
    _SPLIT_DIR = osp.join(osp.dirname(osp.dirname(__file__)), "common", "kitscenes_splits")

    _DEFAULT_SAMPLE_PROBS = {"random": 0.4, "temporal": 0.4, "spatial": 0.2}
    # P(ordered/video sequence) for the temporal mode; the viewer reads this off
    # the instance via /load getattr (single source of truth, like max_interval).
    _DEFAULT_VIDEO_PROB = 1.0

    def __init__(self, ROOT, *args, video=True, max_interval=10, nvs_sample=True,
                 cameras=None, min_frames=None, sample_probs=None, scan_workers=32,
                 video_prob=None, block_shuffle=None, fix_interval_prob=None,
                 **kwargs):
        self.ROOT = ROOT
        self.video = video
        self.is_metric = True
        self.max_interval = max_interval
        self.nvs_sample = nvs_sample
        self.cameras = cameras
        self._min_frames = min_frames
        self.sample_probs = dict(sample_probs) if sample_probs else dict(self._DEFAULT_SAMPLE_PROBS)
        self.video_prob = video_prob if video_prob is not None else self._DEFAULT_VIDEO_PROB
        # -1 == full permutation (extract_view_sequence block_shuffle=None) when unordered.
        self.block_shuffle = block_shuffle if block_shuffle is not None else -1
        self.fix_interval_prob = fix_interval_prob if fix_interval_prob is not None else 0.7
        self.scan_workers = scan_workers
        self._h5_cache = None
        super().__init__(*args, **kwargs)
        self._load_data()

    # ------------------------------------------------------------------
    # split resolution
    # ------------------------------------------------------------------
    def _allowed_uuids(self):
        """Set of scene UUIDs allowed for the current split (None = no filter)."""
        split = self.split if self.split is not None else "train"
        if split not in self._SPLIT_POOLS:
            print(f"[KITScenes_H5] split={split!r} not in {list(self._SPLIT_POOLS)}; "
                  f"using ALL h5 files under ROOT")
            return None
        pool_files = self._SPLIT_POOLS[split]
        uuids = set()
        n_split_files = 0
        for name in pool_files:
            path = osp.join(self._SPLIT_DIR, f"{name}.txt")
            if not osp.exists(path):
                print(f"[KITScenes_H5] WARNING missing split file: {path}")
                continue
            n_split_files += 1
            with open(path) as f:
                uuids.update(s.strip() for s in f if s.strip())
        # If NO split file was found at all, fall back to no filter (use every
        # h5 under ROOT) rather than an empty allow-set that would reject all
        # files -> FileNotFoundError. An empty set from *present* but empty
        # split files is still a real (kept) filter.
        if n_split_files == 0:
            print(f"[KITScenes_H5] split={split!r}: no split files under "
                  f"{self._SPLIT_DIR}; using ALL h5 files under ROOT")
            return None
        print(f"[KITScenes_H5] split={split!r} -> pools {pool_files} -> "
              f"{len(uuids)} scene UUIDs")
        return uuids

    # ------------------------------------------------------------------
    # metadata
    # ------------------------------------------------------------------
    def _cache_path(self):
        tag = "all" if self.cameras is None else "-".join(sorted(self.cameras))
        split = self.split if self.split is not None else "train"
        nv = self.num_views
        return osp.join(
            self.ROOT,
            f"cached_metadata_{self._CACHE_TAG}_v{self.CACHE_VERSION}_{split}_{tag}_{nv}views.pkl",
        )

    def _accept_h5_path(self, h5_path):
        """Dataset-specific filesystem filter before opening an H5.

        The default accepts every ``*.h5`` discovered recursively. Subclasses
        may reject durable backup/quarantine files that still carry an H5
        suffix but are not training scenes.
        """
        return True

    def _load_data(self):
        cache_file = self._cache_path()
        if osp.exists(cache_file):
            print(f"[KITScenes_H5] loading cached metadata: {cache_file}")
            with open(cache_file, "rb") as f:
                d = pickle.load(f)
            self.scenes = d["scenes"]
            self.scene_h5 = d["scene_h5"]
            self.scene_cams = d["scene_cams"]
            self.scene_cam_nrows = d["scene_cam_nrows"]
            self.scene_cam_frameidx = d["scene_cam_frameidx"]
            self.scene_cam_hw = d["scene_cam_hw"]
            self.scene_img_list = d["scene_img_list"]
            self.sceneids = d["sceneids"]
            self.start_img_ids = d["start_img_ids"]
            return

        allowed = self._allowed_uuids()
        h5_paths = []
        root_abs = osp.abspath(self.ROOT)
        for dirpath, _, filenames in os.walk(root_abs):
            for fn in filenames:
                if not fn.endswith(".h5"):
                    continue
                path = osp.join(dirpath, fn)
                if not self._accept_h5_path(path):
                    continue
                if allowed is not None and fn[:-3] not in allowed:
                    continue
                h5_paths.append(path)
        h5_paths.sort()
        if not h5_paths:
            raise FileNotFoundError(
                f"No matching .h5 files under {self.ROOT} for split={self.split!r}"
            )

        min_frames = self._min_frames if self._min_frames is not None else (
            max(self.num_views // 3, 3) if self.allow_repeat else self.num_views
        )

        t0 = time.time()
        print(f"[KITScenes_H5] scanning {len(h5_paths)} H5 files "
              f"(workers={self.scan_workers})...")
        scan_args = [(p, self.cameras) for p in h5_paths]
        raw = {}
        with ThreadPoolExecutor(max_workers=self.scan_workers) as ex:
            futs = {ex.submit(_read_h5_meta, a): a[0] for a in scan_args}
            for fut in as_completed(futs):
                result = fut.result()
                if result is not None:
                    h5path, scene_id, used_ci, cam_nrows, cam_frameidx, cam_hw = result
                    raw[h5path] = (scene_id, used_ci, cam_nrows, cam_frameidx, cam_hw)
        print(f"[KITScenes_H5] scan done in {time.time()-t0:.1f}s  "
              f"({len(raw)}/{len(h5_paths)} readable)")

        scenes, scene_h5 = [], []
        scene_cams, scene_cam_nrows, scene_cam_frameidx, scene_cam_hw = [], [], [], []
        scene_img_list, sceneids = [], []

        offset = 0
        for h5path in h5_paths:
            if h5path not in raw:
                continue
            scene_id, used_ci, cam_nrows, cam_frameidx, cam_hw = raw[h5path]
            total_rows = sum(cam_nrows[ci] for ci in used_ci)
            # each scene must have enough total views to fill a group
            if total_rows < min_frames:
                continue
            j = len(scenes)
            scenes.append(scene_id)
            scene_h5.append(h5path)
            scene_cams.append(used_ci)
            scene_cam_nrows.append(cam_nrows)
            scene_cam_frameidx.append(cam_frameidx)
            scene_cam_hw.append(cam_hw)
            scene_img_list.append(np.arange(offset, offset + total_rows, dtype=np.int64))
            sceneids.extend([j] * total_rows)
            offset += total_rows

        self.scenes = scenes
        self.scene_h5 = scene_h5
        self.scene_cams = scene_cams
        self.scene_cam_nrows = scene_cam_nrows
        self.scene_cam_frameidx = scene_cam_frameidx
        self.scene_cam_hw = scene_cam_hw
        self.scene_img_list = scene_img_list
        self.sceneids = np.array(sceneids, dtype=np.int64)
        self.start_img_ids = np.arange(offset, dtype=np.int64)

        print(f"[KITScenes_H5] {len(self.scenes)} scenes, {offset} total views")
        try:
            tmp = cache_file + f".tmp.{os.getpid()}"
            with open(tmp, "wb") as f:
                pickle.dump(
                    dict(
                        scenes=self.scenes,
                        scene_h5=self.scene_h5,
                        scene_cams=self.scene_cams,
                        scene_cam_nrows=self.scene_cam_nrows,
                        scene_cam_frameidx=self.scene_cam_frameidx,
                        scene_cam_hw=self.scene_cam_hw,
                        scene_img_list=self.scene_img_list,
                        sceneids=self.sceneids,
                        start_img_ids=self.start_img_ids,
                    ),
                    f,
                )
            os.replace(tmp, cache_file)
        except Exception as e:
            print(f"[KITScenes_H5] cache write failed: {e}")
            if osp.exists(tmp):
                try:
                    os.remove(tmp)
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # dataset protocol
    # ------------------------------------------------------------------
    def __len__(self):
        return len(self.start_img_ids)

    def get_image_num(self):
        return sum(sum(nrows.values()) for nrows in self.scene_cam_nrows)

    def get_stats(self):
        return f"{len(self)} groups over {len(self.scenes)} physical scenes"

    def _get_h5(self, path):
        if self._h5_cache is None:
            self._h5_cache = H5FileCache(max_open=8)
        return self._h5_cache.get(path)

    @staticmethod
    def _rebuild_depth(idx, val, H, W):
        depth = np.zeros(H * W, dtype=np.float32)
        if len(idx):
            depth[idx.astype(np.int64)] = val.astype(np.float32)
        return depth.reshape(H, W)

    def _clean_depth(self, depth, *, sparse):
        # Missing LiDAR returns are zeros. A dense edge filter would remove
        # every isolated measurement along with its zero-valued neighbours.
        return clean_depth(depth, None if sparse else self._EDGE_RTOL, self._FAR_CLAMP_M)

    # ------------------------------------------------------------------
    # sampling modes -> list of (ci, row) pairs
    # ------------------------------------------------------------------
    def _sample_temporal(self, scene_id, num_views, rng):
        """Mode 2: one random camera, time-ordered rows."""
        cams = self.scene_cams[scene_id]
        nrows = self.scene_cam_nrows[scene_id]
        if getattr(self, "_strict_no_repeat", False):
            eligible = [ci for ci in cams if nrows[ci] >= num_views]
            if not eligible:
                return self._sample_all_unique(scene_id, num_views, rng)
            ci = int(rng.choice(eligible))
        else:
            ci = int(rng.choice(cams))
        n = nrows[ci]
        row_ids = list(range(n))
        ref = int(rng.integers(max(1, n - num_views + 1)))
        pos, ordered_video = self.extract_view_sequence(
            num_views, ref, row_ids, rng,
            max_interval=self.max_interval, video_prob=self.video_prob,
            fix_interval_prob=self.fix_interval_prob,
            block_shuffle=self.resolve_block_shuffle(self.block_shuffle),
        )
        pairs = [(ci, int(row_ids[p])) for p in pos]
        return pairs, ordered_video

    def _sample_spatial(self, scene_id, num_views, rng):
        """Mode 3: multi-frame spatial. Take ALL cameras sharing a source frame
        (matched by frame_idx); draw one fixed random interval for this sample.

        Uses a reference camera's row grid to pick frame instants, then matches
        each other camera's row whose frame_idx equals that instant.
        """
        cams = self.scene_cams[scene_id]
        nrows = self.scene_cam_nrows[scene_id]
        fidx = self.scene_cam_frameidx[scene_id]
        ncam = len(cams)
        ref_ci = int(rng.choice(cams))
        ref_fi = fidx[ref_ci]
        nref = nrows[ref_ci]

        k = max(1, -(-num_views // ncam))          # ceil(num_views / ncam) frames
        stride = self.sample_fixed_interval(
            rng, self.max_interval, nref, k - 1)
        if k > 1:
            span = (k - 1) * stride
            if span > nref - 1:
                stride = max(1, (nref - 1) // (k - 1))
                span = (k - 1) * stride
            max_start = max(0, nref - 1 - span)
        else:
            max_start = nref - 1
        r0 = int(rng.integers(max_start + 1))
        ref_rows = [min(nref - 1, r0 + i * stride) for i in range(k)]

        # per-camera frame->row lookup, built once
        fi_to_row = {ci: {int(fv): r for r, fv in enumerate(fidx[ci])} for ci in cams}

        groups = []
        for rr in ref_rows:
            num_selected = sum(len(group) for group in groups)
            if num_selected >= num_views:
                break
            frame_no = int(ref_fi[rr])
            cam_perm = list(rng.permutation(ncam))
            group = []
            for ci_local in cam_perm:
                if num_selected + len(group) >= num_views:
                    break
                ci = cams[ci_local]
                row = fi_to_row[ci].get(frame_no)
                if row is not None:
                    group.append((ci, row))
            if group:
                groups.append(group)
        pairs, _ = self.order_spatial_groups(
            groups, rng, self.spatial_ordered_prob
        )
        return pairs, False

    def _sample_random(self, scene_id, num_views, rng):
        """Mode 1: random (camera, row) pairs on a max_interval-strided row grid."""
        cams = self.scene_cams[scene_id]
        nrows = self.scene_cam_nrows[scene_id]
        candidates = []
        for ci in cams:
            n = nrows[ci]
            stride = max(1, min(int(self.max_interval), n))
            phase = int(rng.integers(stride))
            grid = list(range(phase, n, stride)) or [0]
            candidates.extend((ci, r) for r in grid)
        candidates = candidates or [(cams[0], 0)]
        if getattr(self, "_tiered_sampling_mode", None) is None:
            idx = rng.choice(
                len(candidates),
                size=num_views,
                replace=len(candidates) < num_views,
            )
            return [candidates[i] for i in idx], False
        if (
            getattr(self, "_strict_no_repeat", False)
            and len(candidates) < num_views
        ):
            return self._sample_all_unique(scene_id, num_views, rng)
        return (
            self.sample_unique_first(
                candidates,
                num_views,
                rng,
                label="KITScenes camera views",
            ),
            False,
        )

    def _sample_all_unique(self, scene_id, num_views, rng):
        candidates = [
            (ci, row)
            for ci in self.scene_cams[scene_id]
            for row in range(self.scene_cam_nrows[scene_id][ci])
        ]
        return (
            self.sample_unique_first(
                candidates,
                num_views,
                rng,
                label="KITScenes scene views",
            ),
            False,
        )

    def _fetch_views(self, idx, resolution, rng, num_views):
        start_id = int(self.start_img_ids[idx])
        scene_id = int(self.sceneids[start_id])
        h5path = self.scene_h5[scene_id]
        f = self._get_h5(h5path)
        label = self.scenes[scene_id]

        modes = list(self.sample_probs.keys())
        probs = np.array([self.sample_probs[m] for m in modes], dtype=np.float64)
        probs = probs / probs.sum()
        mode = modes[int(rng.choice(len(modes), p=probs))]

        if mode == "temporal":
            pairs, ordered_video = self._sample_temporal(scene_id, num_views, rng)
        elif mode == "spatial":
            pairs, ordered_video = self._sample_spatial(scene_id, num_views, rng)
        else:
            pairs, ordered_video = self._sample_random(scene_id, num_views, rng)
        if (
            getattr(self, "_strict_no_repeat", False)
            and len(set(pairs)) < num_views
        ):
            pairs, ordered_video = self._sample_all_unique(
                scene_id, num_views, rng
            )

        use_inf = getattr(self, "depth_enhancement", False)
        use_moge = getattr(self, "normal_enhancement", False)

        readers = {}
        views = []
        for (ci, row) in pairs:
            g = f[f"cam{ci}"]
            H, W = int(g.attrs["height"]), int(g.attrs["width"])

            if ci not in readers:
                readers[ci] = FrameReader(g, normals=use_moge, depth=use_inf and "infinidepth_depth" in g)
            try:
                image, depth, normalmap = readers[ci].read(row)
            except CorruptRGB:
                continue
            sparse = depth is None
            if sparse:
                depth = self._rebuild_depth(
                    np.asarray(g["depth_idx"][row]), np.asarray(g["depth_val"][row]), H, W)
            depth = np.nan_to_num(depth, nan=0, posinf=0, neginf=0)
            depth = self._clean_depth(depth, sparse=sparse)

            intrinsics = g["intrinsics"][row].astype(np.float32).copy()
            camera_pose = g["poses"][row].astype(np.float32).copy()  # c2w world

            try:
                image, depth, intrinsics, normal = self._apply_crop_and_resize(
                    image, depth, intrinsics, resolution, rng=rng,
                    info=(label, ci, row), normalmap=normalmap,
                )
            except Exception:  # skip bad view (bad intrinsics/decode/shape); padded later
                continue

            views.append(
                dict(
                    img=image,
                    depthmap=depth,
                    normals=normal,
                    camera_poses=camera_pose,
                    camera_intrs=intrinsics,
                    dataset=self.DATASET_NAME,
                    label=label,
                    instance=f"{label}/cam{ci}/{row}",
                    is_metric=self.is_metric,
                    is_video=ordered_video,
                    nvs_sample=self.nvs_sample,
                    scale_norm=True,
                    cam_align=True,
                )
            )

        while 0 < len(views) < num_views:
            views.append(copy_view(views[-1]))
        return views
