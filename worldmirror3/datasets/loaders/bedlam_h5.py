"""H5-backed BEDLAM multi-view loader.

BEDLAM (synthetic human crowds) packed by
the native H5 packer -- ONE H5 per *sequence*
(a short camera-trajectory clip whose frames share one world frame; different
seqs never share a frame -> seq is the "scene" granularity).

Layout expected (one H5 per seq):
    {ROOT}/{source_scene}/{seq}.h5
    e.g. {ROOT}/{scene}/seq_000000.h5

H5 schema (format_version=1, see the packer header):
    attrs: num_frames,height,width,dataset_name,scene,source_scene,fps
    rgb           vlen[uint8]  [N]       JPEG-95 bytes
    depth         float16      [N,H,W]   metres, sky=-1, invalid=0
    intrinsics    float32      [N,3,3]
    poses         float32      [N,4,4]   c2w (OpenCV cam -> Unreal world, metric)
    frame_indices int32        [N]

Modeled on ``dl3dv_h5.DL3DV_H5_Multi`` (the recommended simple template).
"""
import os
import os.path as osp

import h5py
import hdf5plugin  # noqa: F401  (registers Blosc2 with libhdf5 at import)
import numpy as np
from wm_common.data.normals import decode_normal
from wm_common.data.storage.frames import FrameReader

from worldmirror3.datasets.common.multiview_dataset import MultiViewDataset
from worldmirror3.datasets.common.io_utils import load_or_build_cache


# -----------------------------------------------------------------------------
# Backdrop blacklist: source_scenes whose far depth is a flat painted matte/cyclorama,
# not real geometry. These are the open-field `cam_random_*` scenes (no buildings /
# enclosure) where the RGB shows distant trees/buildings but the depth is a smooth
# gradient with no structure at ~65-70m -> corrupts far-depth supervision. Confirmed
# by per-scene RGB|depth gallery review (vs stadium/suburb/gym which ARE real geometry
# even when far). Excluded at discovery time so they never enter training/the viewer.
BACKDROP_SCENES = {
    "20221010_3_1000_batch01hand",        # forest clearing
    "20221017_3_1000_batch01hand",        # open lot
    "20221018_3-8_250_batch01hand",       # railyard field
    "20221019_3_250_highbmihand",         # open lot
}


# -----------------------------------------------------------------------------
# Per-worker LRU cache of open H5 file handles (pickle-safe via lazy re-open)
# -----------------------------------------------------------------------------
from wm_common.data.storage.handles import H5FileCache


class BEDLAM_H5_Multi(MultiViewDataset):
    """H5-backed BEDLAM loader (one H5 per seq)."""

    _DEFAULT_VIDEO_PROB = 0.5  # call previously relied on function default 0.5

    def __init__(self, *args, ROOT, video=True, max_interval=1, nvs_sample=True,
                 scan_workers=32, video_prob=None, block_shuffle=None,
                 fix_interval_prob=None, **kwargs):
        self.ROOT = ROOT
        self.video = video
        # Source is 30fps with small inter-frame baseline; a modest max_interval
        # gives a useful triangulation baseline at sampling time (§XXVI.D).
        self.max_interval = max_interval
        self.nvs_sample = nvs_sample
        self.is_metric = True            # Unreal metric depth (cm/100 -> m)
        self.scan_workers = scan_workers
        self.video_prob = video_prob if video_prob is not None else self._DEFAULT_VIDEO_PROB
        self.block_shuffle = block_shuffle if block_shuffle is not None else 25
        self.fix_interval_prob = fix_interval_prob if fix_interval_prob is not None else 0.5
        super().__init__(*args, **kwargs)

        self._load_data()
        self._h5_cache = None  # lazy init per worker process

    # ------------------------------------------------------------------ meta
    def _cache_path(self):
        # _bd2 suffix: cache schema bumped when BACKDROP_SCENES exclusion was added
        # (old caches included the painted-matte scenes; force a rebuild).
        if self.num_views <= 24:
            return osp.join(self.ROOT, "cached_metadata_bedlam_bd2.h5")
        return osp.join(self.ROOT, f"cached_metadata_bedlam_bd2_{self.num_views}views.h5")

    def _discover_h5(self):
        """Return sorted list of (scene_rel, h5_path) where scene_rel = src_scene/seq.

        Skips BACKDROP_SCENES (painted-matte far depth, see top of file)."""
        out = []
        for src_scene in sorted(os.listdir(self.ROOT)):
            if src_scene in BACKDROP_SCENES:
                continue
            sd = osp.join(self.ROOT, src_scene)
            if not osp.isdir(sd):
                continue
            for fname in sorted(os.listdir(sd)):
                if fname.endswith(".h5") and not fname.startswith("cached_metadata"):
                    out.append((osp.join(src_scene, fname[:-3]), osp.join(sd, fname)))
        return out

    def _load_data(self):
        cache_file = self._cache_path()

        def _load(path):
            with h5py.File(path, "r") as hf:
                self.scenes = [x.decode("utf-8") for x in hf["scenes"][:]]
                self.sceneids = hf["sceneids"][:]
                self.images = [x.decode("utf-8") for x in hf["images"][:]]
                self.start_img_ids = hf["start_img_ids"][:]
                self.scene_img_list = [np.array(x, dtype=np.int64) for x in hf["scene_img_list"]]

        # Coordinate cache creation across DDP ranks: only rank-0 builds+writes
        # (tmp -> atomic rename), other ranks barrier then poll-and-load. This
        # replaces the old "every rank opens h5py.File(cache,'w')" which raced on
        # the HDF5 file lock -> [Errno 11] Resource temporarily unavailable.
        load_or_build_cache(
            cache_file, _load, self._build_metadata, self._save_cache,
            name="BEDLAM_H5",
        )

    def _build_metadata(self):
        from concurrent.futures import ThreadPoolExecutor, as_completed

        print(f"[BEDLAM_H5] Building metadata from H5 files under {self.ROOT}")
        h5_list = self._discover_h5()

        # Parallel attr scan (opening many files serially is slow)
        def _read_attrs(item):
            scene_rel, h5path = item
            try:
                import hdf5plugin, h5py  # noqa
                with h5py.File(h5path, "r", locking=False) as f:
                    return scene_rel, int(f.attrs["num_frames"])
            except Exception as e:
                print(f"[BEDLAM_H5] skip {h5path}: {e}")
                return None

        nframes = {}
        with ThreadPoolExecutor(max_workers=self.scan_workers) as ex:
            futs = {ex.submit(_read_attrs, it): it for it in h5_list}
            for fut in as_completed(futs):
                r = fut.result()
                if r:
                    nframes[r[0]] = r[1]

        offset = 0
        scenes, sceneids, images, scene_img_list, start_img_ids = [], [], [], [], []
        j = 0
        for scene_rel, _ in h5_list:          # iterate sorted list for determinism
            if scene_rel not in nframes:
                continue
            n = nframes[scene_rel]
            cut_off = self.num_views if not self.allow_repeat else max(self.num_views // 3, 3)
            if n < cut_off:
                continue
            img_ids = list(np.arange(n) + offset)
            scenes.append(scene_rel)
            scene_img_list.append(img_ids)
            sceneids.extend([j] * n)
            images.extend([f"{scene_rel}_{i:04d}" for i in range(n)])
            start_img_ids.extend(img_ids[: n - cut_off + 1])
            offset += n
            j += 1

        self.scenes = scenes
        self.sceneids = np.array(sceneids, dtype=np.int64)
        self.images = images
        self.start_img_ids = np.array(start_img_ids, dtype=np.int64)
        self.scene_img_list = [np.array(x, dtype=np.int64) for x in scene_img_list]

    def _save_cache(self, tmp_path):
        os.makedirs(osp.dirname(tmp_path), exist_ok=True)
        vlen_i64 = h5py.vlen_dtype(np.dtype("int64"))
        with h5py.File(tmp_path, "w") as hf:
            hf.create_dataset("scenes", data=np.array(self.scenes, dtype=object),
                              dtype=h5py.string_dtype(encoding="utf-8"),
                              compression="lzf", chunks=True)
            hf.create_dataset("sceneids", data=self.sceneids, compression="lzf", chunks=True)
            hf.create_dataset("images", data=np.array(self.images, dtype=object),
                              dtype=h5py.string_dtype(encoding="utf-8"),
                              compression="lzf", chunks=True)
            hf.create_dataset("start_img_ids", data=self.start_img_ids,
                              compression="lzf", chunks=True)
            ds = hf.create_dataset("scene_img_list", (len(self.scene_img_list),), dtype=vlen_i64)
            for i, arr in enumerate(self.scene_img_list):
                ds[i] = arr

    def __len__(self):
        return len(self.start_img_ids)

    def get_image_num(self):
        return len(self.images)

    # ------------------------------------------------------------------ runtime
    def _get_h5(self, scene_path):
        if self._h5_cache is None:
            self._h5_cache = H5FileCache(max_open=8, libver="latest", swmr=False)
        return self._h5_cache.get(scene_path)

    def _local_index(self, view_global_id, scene_id):
        first_global = int(self.scene_img_list[scene_id][0])
        return int(view_global_id) - first_global

    def _fetch_views(self, idx, resolution, rng, num_views, attempts=0):
        # Phase 1: select views (UNCHANGED -- preserves all randomness)
        start_id = self.start_img_ids[idx]
        scene_id = self.sceneids[start_id]
        all_image_ids = self.scene_img_list[scene_id]
        pos, ordered_video = self.extract_view_sequence(
            num_views, start_id, all_image_ids.tolist(), rng,
            max_interval=self.max_interval, video_prob=self.video_prob,
            fix_interval_prob=self.fix_interval_prob,
            block_shuffle=self.resolve_block_shuffle(self.block_shuffle),
        )
        image_idxs = np.array(all_image_ids)[pos]

        scene_rel = self.scenes[scene_id]              # "{source_scene}/{seq}"
        h5_path = osp.join(self.ROOT, scene_rel + ".h5")
        f = self._get_h5(h5_path)

        reader = FrameReader(f)
        K_ds = f["intrinsics"]
        P_ds = f["poses"]
        # v2 H5 stores a precomputed GT normal (uint8-encoded). When present we read
        # + decode it and pass it through _apply_crop_and_resize(normalmap=...) so the
        # crop/resize follows the SAME pipeline as the online path (and as Co3D/WildRGBD
        # moge_normal) -- saving the per-view Depth2Normal compute at train time.

        views = []
        for view_global_id in image_idxs:
            local_idx = self._local_index(view_global_id, scene_id)

            rgb_image, depthmap, raw_normal = reader.read_raw(local_idx)
            intrinsics = K_ds[local_idx].astype(np.float32)
            camera_pose = P_ds[local_idx].astype(np.float32)

            normal_in = decode_normal(raw_normal, depthmap, min_length=1e-6) if raw_normal is not None else None

            rgb_image, depthmap, intrinsics, normal = self._apply_crop_and_resize(
                rgb_image, depthmap, intrinsics, resolution,
                rng=rng, info=int(view_global_id), normalmap=normal_in,
            )

            num_valid = (depthmap > 0.0).sum()
            if num_valid == 0 or (not np.isfinite(camera_pose).all()):
                if attempts >= 5:
                    raise RuntimeError(f"No usable views in {type(self).__name__} at index {idx}")
                return self._fetch_views(idx, resolution, rng, num_views, attempts + 1)

            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap.astype(np.float32),
                    normals=normal,
                    camera_poses=camera_pose.astype(np.float32),
                    camera_intrs=intrinsics.astype(np.float32),
                    dataset="bedlam",
                    label=scene_rel + f"_{self._local_index(view_global_id, scene_id):04d}",
                    instance=osp.join(self.ROOT, scene_rel + ".h5",
                                      str(self._local_index(view_global_id, scene_id))),
                    is_metric=self.is_metric,
                    is_video=ordered_video,
                    nvs_sample=self.nvs_sample,
                    scale_norm=True,
                    cam_align=True,
                )
            )
        assert len(views) == num_views
        return views

    def __del__(self):
        try:
            if getattr(self, "_h5_cache", None) is not None:
                self._h5_cache.close_all()
        except Exception:
            pass
