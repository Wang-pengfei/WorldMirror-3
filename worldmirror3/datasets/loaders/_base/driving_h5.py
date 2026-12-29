"""Camera-major driving scenes with temporal, spatial and random view sampling."""
from wm_common.data.storage.frames import clean_depth
import json
import os
import os.path as osp
import pickle
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import hdf5plugin  # noqa: F401  (registers Blosc2 BEFORE h5py reads)
import numpy as np

from worldmirror3.datasets.common.multiview_dataset import MultiViewDataset
from worldmirror3.datasets.common.h5.views import copy_view
from wm_common.data.storage.frames import CorruptRGB, FrameReader
from worldmirror3.datasets.common.ad_infinidepth import load_skip_set, is_cam_skipped


def _read_h5_attrs(h5path):
    try:
        import hdf5plugin as _hp  # noqa: F401
        import h5py as _h5
        with _h5.File(h5path, "r", locking=False) as f:
            V = int(f.attrs["num_views"])
            ncam = int(f.attrs["num_cameras"])
            cams = json.loads(f.attrs["camera_names"])
            scene_id = f.attrs.get("scene_uuid", osp.basename(h5path)[:-3])
        return h5path, scene_id, V, ncam, cams
    except Exception as e:
        print(f"[DrivingH5] skip {osp.basename(h5path)}: {e}")
        return None


from wm_common.data.storage.handles import H5FileCache


class DrivingH5(MultiViewDataset):
    """One H5 per scene, with sparse LiDAR and optional dense depth and normals."""

    CACHE_VERSION = 2
    _DEFAULT_SAMPLE_PROBS = {"random": 0.4, "temporal": 0.4, "spatial": 0.2}

    # P(ordered/video sequence) for temporal mode. 0.9 => 10% of temporal samples
    # shuffled to unordered (== old shuffle_prob=0.1 post-hoc layer; spatial/random
    # already unordered). Single source of truth: self.video_prob, read by the viewer
    # via /load getattr (like max_interval).
    _DEFAULT_VIDEO_PROB = 0.9

    def __init__(self, *args, ROOT, max_interval=None, nvs_sample=True,
                 sample_probs=None, video_prob=None, block_shuffle=None,
                 fix_interval_prob=None, scan_workers=32, test_scene_file=None,
                 eval_split=None, min_frames=None,
                 depth_enhancement=True, normal_enhancement=True,
                 infinidepth_edge_rtol=..., far_clamp_m=..., **kwargs):
        # Explicit None disables filtering. Omitted settings use the source defaults.
        if infinidepth_edge_rtol is ...:
            infinidepth_edge_rtol = self.EDGE_RTOL
        if far_clamp_m is ...:
            far_clamp_m = self.FAR_CLAMP_M
        self.ROOT = ROOT
        self.video = True
        self.is_metric = True
        self.max_interval = max_interval if max_interval is not None else self._DEFAULT_MAX_INTERVAL
        self.video_prob = video_prob if video_prob is not None else self._DEFAULT_VIDEO_PROB
        # -1 == full permutation (extract_view_sequence block_shuffle=None) when unordered.
        self.block_shuffle = block_shuffle if block_shuffle is not None else -1
        self.fix_interval_prob = fix_interval_prob if fix_interval_prob is not None else 0.7
        self.nvs_sample = nvs_sample
        self.sample_probs = dict(sample_probs) if sample_probs else dict(self._DEFAULT_SAMPLE_PROBS)
        self.scan_workers = scan_workers
        self.test_scene_file = test_scene_file
        self.eval_split = eval_split
        self._min_frames = min_frames
        self._h5_cache = None
        self._skip_set = load_skip_set(self.SKIP_KEY)   # camera-level skip (safety net)
        # Extra edge_mask applied to the DENSE infinidepth branch at fetch time.
        # infinidepth produces sky-attached predictions where distant-sky pixels
        # meet near-scene structure, leaving large neighbour depth jumps that
        # destabilise gradient_loss / depth2normal. A depth_edge pass at load
        # time removes those residual edges. NOT applied to the sparse LiDAR
        # branch: that path is already <10% dense, and depth_edge would kill
        # 90%+ of the valid returns. Set to ``None`` or 0 to disable.
        self.infinidepth_edge_rtol = (
            float(infinidepth_edge_rtol) if infinidepth_edge_rtol else None
        )
        # Far-depth clamp (metres): zero depth beyond this dataset's LiDAR
        # reach -- infinidepth extrapolates past the range it was distilled
        # toward, so far pixels are unreliable. Applied to BOTH depth
        # branches at fetch time. 0/None disables.
        self.far_clamp_m = float(far_clamp_m) if far_clamp_m else 0.0
        super().__init__(*args, depth_enhancement=depth_enhancement,
                         normal_enhancement=normal_enhancement, **kwargs)
        if self.split is None:
            self.split = "train"
        self._load_data()

    # ------------------------------------------------------------------ which split dir
    def _resolve_split_dirs(self):
        """On-disk split subdir names to scan, from DEFAULT_SPLIT_DIRS. A None entry
        means \'no split subdir\' (scenes/H5 live directly under ROOT) -> "". Only
        keep dirs that exist; the packer's actual layout drives this."""
        cands = ["" if d is None else d for d in self.DEFAULT_SPLIT_DIRS]
        out = [d for d in cands if osp.isdir(osp.join(self.ROOT, d) if d else self.ROOT)]
        return out or cands[:1]

    def _cache_path(self):
        sk = ""
        if self._skip_set:
            import hashlib
            sk = "_skip" + hashlib.md5(
                ",".join(sorted(self._skip_set)).encode()).hexdigest()[:8]
        return osp.join(
            self.ROOT,
            f"cached_metadata_{self.DATASET_NAME.lower()}_h5_v{self.CACHE_VERSION}_{self.split}_{self.num_views}views{sk}.pkl",
        )

    def _scan_h5_files(self):
        out = []
        for sd_name in self._resolve_split_dirs():
            split_dir = osp.join(self.ROOT, sd_name)
            if not osp.isdir(split_dir):
                continue
            for scene in sorted(os.listdir(split_dir)):
                sp = osp.join(split_dir, scene)
                if osp.isdir(sp):
                    for fn in sorted(os.listdir(sp)):
                        if fn.endswith(".h5") and not fn.startswith("cached"):
                            out.append(osp.join(sp, fn))
                elif sp.endswith(".h5") and not scene.startswith("cached"):
                    out.append(sp)
        out.sort()
        return out

    def _load_data(self):
        cache_file = self._cache_path()
        if osp.exists(cache_file):
            try:
                with open(cache_file, "rb") as fh:
                    d = pickle.load(fh)
                self.scenes = d["scenes"]
                self.scene_h5 = d["scene_h5"]
                self.scene_cams = d["scene_cams"]
                self.scene_ncam = d["scene_ncam"]
                self.scene_nframe = d["scene_nframe"]
                self.scene_img_list = d["scene_img_list"]
                self.sceneids = d["sceneids"]
                self.start_img_ids = d["start_img_ids"]
                return
            except Exception as e:
                print(f"[{self.DATASET_NAME}_H5] cache load failed: {e}; rebuild")

        h5_paths = self._scan_h5_files()
        if not h5_paths:
            raise FileNotFoundError(f"No .h5 under {self.ROOT} for split={self.split}")

        # optional eval-split filter by scene-uuid file
        allowed = None
        if self.test_scene_file and self.eval_split:
            with open(self.test_scene_file) as fh:
                test_scenes = set(json.load(fh))
            allowed = (lambda u: u in test_scenes) if self.eval_split == "test" \
                else (lambda u: u not in test_scenes)

        min_frames = self._min_frames if self._min_frames is not None else (
            max(self.num_views // 3, 3) if self.allow_repeat else self.num_views
        )

        t0 = time.time()
        print(f"[{self.DATASET_NAME}_H5] scanning {len(h5_paths)} H5 (workers={self.scan_workers})...")
        raw = {}
        with ThreadPoolExecutor(max_workers=self.scan_workers) as ex:
            futs = {ex.submit(_read_h5_attrs, p): p for p in h5_paths}
            for fut in as_completed(futs):
                r = fut.result()
                if r:
                    raw[r[0]] = r[1:]
        print(f"[{self.DATASET_NAME}_H5] scan done in {time.time()-t0:.1f}s ({len(raw)}/{len(h5_paths)} readable)")

        scenes, scene_h5, scene_cams, scene_ncam, scene_nframe = [], [], [], [], []
        scene_img_list, sceneids = [], []
        offset = 0
        for h5path in h5_paths:           # sorted -> deterministic
            if h5path not in raw:
                continue
            scene_id, V, ncam, cams = raw[h5path]
            if allowed is not None and not allowed(scene_id):
                continue
            if self._skip_set and cams and all(
                    is_cam_skipped(self._skip_set, scene_id, c) for c in cams):
                continue
            if V < min_frames:
                continue
            j = len(scenes)
            scenes.append(scene_id)
            scene_h5.append(h5path)
            scene_cams.append(cams)
            scene_ncam.append(ncam)
            scene_nframe.append(V // ncam if ncam else V)
            scene_img_list.append(np.arange(offset, offset + V, dtype=np.int64))
            sceneids.extend([j] * V)
            offset += V

        self.scenes = scenes
        self.scene_h5 = scene_h5
        self.scene_cams = scene_cams
        self.scene_ncam = scene_ncam
        self.scene_nframe = scene_nframe
        self.scene_img_list = scene_img_list
        self.sceneids = np.asarray(sceneids, dtype=np.int64)
        self.start_img_ids = np.arange(offset, dtype=np.int64)
        print(f"[{self.DATASET_NAME}_H5] {len(self.scenes)} scenes, {offset} views (split={self.split})")

        try:
            tmp = cache_file + f".tmp.{os.getpid()}"
            with open(tmp, "wb") as fh:
                pickle.dump(dict(
                    scenes=self.scenes, scene_h5=self.scene_h5, scene_cams=self.scene_cams,
                    scene_ncam=self.scene_ncam, scene_nframe=self.scene_nframe,
                    scene_img_list=self.scene_img_list, sceneids=self.sceneids,
                    start_img_ids=self.start_img_ids,
                ), fh)
            os.replace(tmp, cache_file)
        except Exception as e:
            print(f"[{self.DATASET_NAME}_H5] cache write failed: {e}")

    # ------------------------------------------------------------------ protocol
    def __len__(self):
        return len(self.start_img_ids)

    def get_image_num(self):
        return int(sum(self.scene_nframe[i] * self.scene_ncam[i] for i in range(len(self.scenes))))

    def get_stats(self):
        return f"{len(self)} groups over {len(self.scenes)} scenes"

    def _get_h5(self, path):
        if self._h5_cache is None:
            self._h5_cache = H5FileCache(max_open=8)
        return self._h5_cache.get(path)

    @staticmethod
    def _rebuild_depth(idx, val, H, W):
        d = np.zeros(H * W, dtype=np.float32)
        if len(idx):
            d[idx.astype(np.int64)] = val.astype(np.float32)
        return d.reshape(H, W)

    # ------------------------------------------------------------------ sampling (kitscenes)
    # local vi = cam_idx * nframe + frame_idx  (matches packer flat layout)
    def _sample_temporal(self, ncam, nframe, num_views, rng):
        ci = int(rng.integers(ncam))
        frame_ids = list(range(nframe))
        ref = int(rng.integers(max(1, nframe - num_views + 1)))
        pos, ordered_video = self.extract_view_sequence(
            num_views, ref, frame_ids, rng,
            max_interval=self.max_interval, video_prob=self.video_prob,
            fix_interval_prob=self.fix_interval_prob,
            block_shuffle=self.resolve_block_shuffle(self.block_shuffle),
        )
        return [ci * nframe + int(frame_ids[p]) for p in pos], ordered_video

    def _sample_spatial(self, ncam, nframe, num_views, rng):
        k = max(1, -(-num_views // ncam))
        stride = self.sample_fixed_interval(
            rng, self.max_interval, nframe, k - 1)
        if k > 1:
            span = (k - 1) * stride
            if span > nframe - 1:
                stride = max(1, (nframe - 1) // (k - 1))
                span = (k - 1) * stride
            max_start = max(0, nframe - 1 - span)
        else:
            max_start = nframe - 1
        f0 = int(rng.integers(max_start + 1))
        frames = [min(nframe - 1, f0 + i * stride) for i in range(k)]
        groups = []
        for fi in frames:
            num_selected = sum(len(group) for group in groups)
            remaining = num_views - num_selected
            if remaining <= 0:
                break
            perm = list(rng.permutation(ncam))
            take = perm if ncam <= remaining else perm[:remaining]
            groups.append([
                int(ci) * nframe + int(fi) for ci in take
            ])
        vis, _ = self.order_spatial_groups(
            groups, rng, self.spatial_ordered_prob
        )
        return vis, False

    def _sample_random(self, ncam, nframe, num_views, rng):
        stride = max(1, min(int(self.max_interval), nframe))
        phase = int(rng.integers(stride))
        grid = list(range(phase, nframe, stride)) or [0]
        cand = np.array([ci * nframe + fi for fi in grid for ci in range(ncam)], dtype=np.int64)
        if getattr(self, "_tiered_sampling_mode", None) is None:
            chosen = rng.choice(
                cand, size=num_views, replace=len(cand) < num_views
            )
            return [int(x) for x in chosen], False
        if getattr(self, "_strict_no_repeat", False) and len(cand) < num_views:
            cand = np.arange(ncam * nframe, dtype=np.int64)
        chosen = self.sample_unique_first(
            cand, num_views, rng, label=f"{self.DATASET_NAME} camera views"
        )
        return [int(x) for x in chosen], False

    def _fetch_views(self, idx, resolution, rng, num_views):
        start_id = int(self.start_img_ids[idx])
        scene_id = int(self.sceneids[start_id])
        ncam = self.scene_ncam[scene_id]
        nframe = self.scene_nframe[scene_id]
        h5path = self.scene_h5[scene_id]
        f = self._get_h5(h5path)
        label = self.scenes[scene_id]
        H, W = int(f.attrs["height"]), int(f.attrs["width"])

        modes = list(self.sample_probs.keys())
        probs = np.array([self.sample_probs[m] for m in modes], dtype=np.float64)
        probs /= probs.sum()
        mode = modes[int(rng.choice(len(modes), p=probs))]
        if (
            mode == "temporal"
            and getattr(self, "_strict_no_repeat", False)
            and nframe < num_views
        ):
            mode = "spatial"
        if mode == "temporal":
            vis, ordered_video = self._sample_temporal(ncam, nframe, num_views, rng)
        elif mode == "spatial":
            vis, ordered_video = self._sample_spatial(ncam, nframe, num_views, rng)
        else:
            vis, ordered_video = self._sample_random(ncam, nframe, num_views, rng)
        if (
            getattr(self, "_strict_no_repeat", False)
            and len(set(vis)) < num_views
        ):
            vis = self.sample_unique_first(
                range(ncam * nframe),
                num_views,
                rng,
                label=f"{self.DATASET_NAME} scene views",
            )
            ordered_video = False


        reader = FrameReader(f, depth=self.depth_enhancement and "infinidepth_depth" in f,
                             normals=self.normal_enhancement and "moge_normal" in f)
        didx_ds = f["depth_idx"]
        dval_ds = f["depth_val"]
        K_ds = f["intrinsics"]
        P_ds = f["poses"]
        fname_ds = f["frame_names"] if "frame_names" in f else None

        views = []
        for vi in vis:
            try:
                image, depth, normal = reader.read(vi)
            except CorruptRGB:
                continue

            if depth is not None:
                depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
                clean_depth(depth, self.infinidepth_edge_rtol, self.far_clamp_m)
            else:
                # Sparse LiDAR branch: do NOT apply depth_edge -- LiDAR returns
                # are already <10% dense and every valid point has invalid
                # neighbours by construction, so the edge mask would wipe most
                # of the signal.
                depth = self._rebuild_depth(
                    np.asarray(didx_ds[vi]), np.asarray(dval_ds[vi]), H, W)
                depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)

                if self.far_clamp_m > 0:
                    depth[depth > self.far_clamp_m] = 0.0
            K = K_ds[vi].astype(np.float32).copy()
            c2w = P_ds[vi].astype(np.float32).copy()

            try:
                image, depth, K, normal = self._apply_crop_and_resize(
                    image, depth, K, resolution, rng=rng, info=(label, int(vi)),
                    normalmap=normal,
                )
            except Exception:  # skip bad view (bad intrinsics/decode/shape); padded later
                continue

            bn = (fname_ds[vi].decode("utf-8") if isinstance(fname_ds[vi], bytes)
                  else str(fname_ds[vi])) if fname_ds is not None else str(int(vi))
            views.append(dict(
                img=image, depthmap=depth.astype(np.float32), normals=normal,
                camera_poses=c2w, camera_intrs=K,
                dataset=self.DATASET_NAME, label=f"{label}/{bn}",
                instance=f"{h5path}::{int(vi)}",
                is_metric=self.is_metric, is_video=ordered_video,
                nvs_sample=self.nvs_sample, scale_norm=True, cam_align=True,
            ))
        while 0 < len(views) < num_views:
            views.append(copy_view(views[-1]))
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
