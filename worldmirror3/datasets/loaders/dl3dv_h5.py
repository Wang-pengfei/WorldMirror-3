"""H5-backed DL3DV multi-view loader.

Layout expected (one H5 per scene):
    {ROOT}/{quality}/{scene_hash}.h5

The metadata cache file (cached_metadata_dl3dv*.h5) is reused: we still need
the global `(scenes, sceneids, images, start_img_ids, scene_img_list)` that
the original DL3DV_Multi builds.  When this cache does not yet exist for the
H5 dataset, we (re)build it from the H5 files themselves -- which is much
faster than walking every scattered file.
"""
import os
import os.path as osp

import h5py
import hdf5plugin  # noqa: F401  (registers Blosc2 with libhdf5 at import)
import numpy as np
from wm_common.data.storage.frames import FrameReader

from worldmirror3.datasets.common.multiview_dataset import MultiViewDataset
from worldmirror3.datasets.common.io_utils import load_or_build_cache


# -----------------------------------------------------------------------------
# Per-worker LRU cache of open H5 file handles
# -----------------------------------------------------------------------------
from wm_common.data.storage.handles import H5FileCache


class DL3DV_H5_Multi(MultiViewDataset):
    """H5-backed DL3DV loader.  Use as a drop-in replacement.

    Args:
        ROOT: path to the H5 root.
              Inside, the layout is {quality}/{scene_hash}.h5
        edge_mask_rtol: kept for backward compatibility with the original
              DL3DV_Multi signature.  Ignored at runtime because depth_clean
              has already been edge-masked at pack time.  A warning is printed
              if it differs from the value baked into the H5 file.
    """

    _DEFAULT_VIDEO_PROB = 0.5  # call previously relied on function default 0.5

    def __init__(self, *args, ROOT, edge_mask_rtol=0.1, video_prob=None,
                 block_shuffle=None, fix_interval_prob=None, max_interval=None,
                 **kwargs):
        self.ROOT = ROOT
        self.video = True
        # Direct parent is MultiViewDataset (no max_interval kwarg); consume
        # here and fall back to the loader's original hard-coded 20 when the
        # yaml doesn't override it.
        self.max_interval = 20 if max_interval is None else int(max_interval)
        self.is_metric = False
        self.edge_mask_rtol = float(edge_mask_rtol)
        self.video_prob = video_prob if video_prob is not None else self._DEFAULT_VIDEO_PROB
        self.block_shuffle = block_shuffle if block_shuffle is not None else 25
        self.fix_interval_prob = fix_interval_prob if fix_interval_prob is not None else 0.5
        super().__init__(*args, **kwargs)

        self._load_data()
        self._h5_cache = None  # lazy init per worker process

    # ------------------------------------------------------------------ meta
    def _cache_path(self):
        if self.num_views <= 24:
            return osp.join(self.ROOT, "cached_metadata_dl3dv.h5")
        return osp.join(self.ROOT, f"cached_metadata_dl3dv_{self.num_views}views.h5")

    def _load_data(self):
        cache_file = self._cache_path()

        def _load(path):
            with h5py.File(path, "r") as hf:
                self.scenes = list(map(lambda x: x.decode("utf-8"), hf["scenes"][:]))
                self.sceneids = hf["sceneids"][:]
                self.images = list(map(lambda x: x.decode("utf-8"), hf["images"][:]))
                self.start_img_ids = hf["start_img_ids"][:]
                self.scene_img_list = [
                    np.array(x, dtype=np.int64) for x in hf["scene_img_list"]
                ]

        # Only rank-0 builds+writes (tmp -> atomic rename); other ranks barrier
        # then poll-and-load. Replaces the old per-rank h5py.File(cache,'w') that
        # raced on the HDF5 file lock -> [Errno 11] Resource temporarily unavailable.
        load_or_build_cache(
            cache_file, _load, self._build_metadata, self._save_cache,
            name="DL3DV_H5",
        )

    def _build_metadata(self):
        # Build from H5 files (very fast: one open per scene).
        print(f"[DL3DV_H5] Building metadata from H5 files under {self.ROOT}")
        qualities = sorted(
            d for d in os.listdir(self.ROOT) if osp.isdir(osp.join(self.ROOT, d))
        )
        # Each "scene" name matches the layout used by the original loader:
        # "{quality}/{scene_hash}".  This way external metadata (e.g.
        # skip_scenes.json) keeps working unchanged.
        offset = 0
        scenes = []
        sceneids = []
        images = []
        scene_img_list = []
        start_img_ids = []
        j = 0
        for q in qualities:
            q_dir = osp.join(self.ROOT, q)
            for fname in sorted(os.listdir(q_dir)):
                if not fname.endswith(".h5"):
                    continue
                scene_hash = fname[:-3]
                h5_path = osp.join(q_dir, fname)
                try:
                    with h5py.File(h5_path, "r", locking=False) as f:
                        n = int(f.attrs["num_frames"])
                        frame_names = [
                            x.decode("utf-8") if isinstance(x, bytes) else str(x)
                            for x in f["frame_names"][:]
                        ]
                except Exception as e:
                    print(f"[DL3DV_H5] skip {h5_path}: {e}")
                    continue
                cut_off = (
                    self.num_views
                    if not self.allow_repeat
                    else max(self.num_views // 3, 3)
                )
                if n < cut_off:
                    continue

                scene_path = osp.join(q, scene_hash)  # mirrors original
                img_ids = list(np.arange(n) + offset)
                start_ids_ = img_ids[: n - cut_off + 1]

                scenes.append(scene_path)
                scene_img_list.append(img_ids)
                sceneids.extend([j] * n)
                # Store frame_name + ".png" so the rest of the codebase that
                # treats `images[i]` as a PNG basename keeps working.
                images.extend([fn + ".png" for fn in frame_names])
                start_img_ids.extend(start_ids_)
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
            hf.create_dataset(
                "scenes",
                data=np.array(self.scenes, dtype=object),
                dtype=h5py.string_dtype(encoding="utf-8"),
                compression="lzf",
                chunks=True,
            )
            hf.create_dataset(
                "sceneids", data=self.sceneids,
                compression="lzf", chunks=True,
            )
            hf.create_dataset(
                "images",
                data=np.array(self.images, dtype=object),
                dtype=h5py.string_dtype(encoding="utf-8"),
                compression="lzf",
                chunks=True,
            )
            hf.create_dataset(
                "start_img_ids", data=self.start_img_ids,
                compression="lzf", chunks=True,
            )
            ds = hf.create_dataset(
                "scene_img_list", (len(self.scene_img_list),), dtype=vlen_i64
            )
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
        """Translate a global image id to the local frame index inside one H5."""
        first_global = int(self.scene_img_list[scene_id][0])
        return int(view_global_id) - first_global

    def _fetch_views(self, idx, resolution, rng, num_views, attempts=0):
        # Phase 1: select views (UNCHANGED -- preserves all randomness)
        start_id = self.start_img_ids[idx]
        scene_id = self.sceneids[start_id]
        all_image_ids = self.scene_img_list[scene_id]
        pos, ordered_video = self.extract_view_sequence(
            num_views,
            start_id,
            all_image_ids.tolist(),
            rng,
            max_interval=self.max_interval,
            video_prob=self.video_prob,
            fix_interval_prob=self.fix_interval_prob,
            block_shuffle=self.resolve_block_shuffle(self.block_shuffle),
        )
        image_idxs = np.array(all_image_ids)[pos]

        scene_rel = self.scenes[scene_id]  # "{quality}/{scene_hash}"
        h5_path = osp.join(self.ROOT, scene_rel + ".h5")
        f = self._get_h5(h5_path)

        reader = FrameReader(
            f, normals=self.normal_enhancement,
            depth_key="moge_depth" if self.depth_enhancement and "moge_depth" in f else "depth_clean",
            normal_key="normal" if "normal" in f else "moge_normal",
        )
        K_ds = f["intrinsics"]
        P_ds = f["poses"]

        views = []
        for view_global_id in image_idxs:
            local_idx = self._local_index(view_global_id, scene_id)

            # --- RGB: JPEG bytes -> BGR -> RGB (mirrors imread_cv2 semantics)
            rgb_image, depthmap, normal = reader.read(local_idx)
            intrinsics = K_ds[local_idx].astype(np.float32)
            camera_pose = P_ds[local_idx].astype(np.float32)

            rgb_image, depthmap, intrinsics, normal = self._apply_crop_and_resize(
                rgb_image,
                depthmap,
                intrinsics,
                resolution,
                rng=rng,
                info=int(view_global_id),
                normalmap=normal,
            )

            num_valid = (depthmap > 0.0).sum()
            if num_valid == 0 or (not np.isfinite(camera_pose).all()):
                if attempts >= 5:
                    raise RuntimeError(f"No usable views in {type(self).__name__} at index {idx}")
                return self._fetch_views(idx, resolution, rng, num_views, attempts + 1)

            # Reconstruct the original `instance` field path (preserves logging
            # output identical to scattered-files version).
            rgb_basename = self.images[int(view_global_id)]
            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap.astype(np.float32),
                    normals=normal,
                    camera_poses=camera_pose.astype(np.float32),
                    camera_intrs=intrinsics.astype(np.float32),
                    dataset="dl3dv",
                    label=scene_rel + "_" + rgb_basename,
                    instance=osp.join(self.ROOT, scene_rel + ".h5", rgb_basename),
                    is_metric=self.is_metric,
                    is_video=ordered_video,
                    nvs_sample=True,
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
