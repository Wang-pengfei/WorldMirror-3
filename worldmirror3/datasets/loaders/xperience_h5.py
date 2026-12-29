"""H5-backed xperience-10m (Ropedia HOMIE) multi-view loader.

Reads per-(scene, episode) H5 files produced by
the native H5 packer.

Layout (flat, one H5 per episode -- each episode is an independent video "scene"):
    {ROOT}/{scene_uuid}_{epN}.h5
(also supports nested {ROOT}/{scene_uuid}/{epN}.h5)

Each H5 carries (format_version=2):
    attrs: num_frames, height, width (== RGB grid), dataset_name="xperience",
           scene_id, episode, fps, baseline_m, main_task, has_confidence,
           depth_native_hw, normal_source="depth2normal", meta_json
    rgb           vlen[uint8]            JPEG-90 bytes per frame (stereo_left, HxW)
    depth         float16 [N, Hd, Wd]    metres, 0 = invalid (NATIVE depth res 256)
    normal        uint8   [N, H, W, 3]   pre-computed Depth2Normal @ RGB grid
                                         (encode_normal_u8; v1 H5 lack this -> online)
    confidence    uint8   [N, Hd, Wd]    stereo confidence (higher = better)
    intrinsics    float32 [N, 3, 3]      pinhole K at the RGB grid
    poses         float32 [N, 4, 4]      c2w (OpenCV cam -> metric world)
    frame_indices int32   [N]

This is an Aria-style egocentric capture: the device (head-mounted) moves
continuously, so every episode is a genuine moving-camera video sequence with
metric depth from the on-board stereo pair.  We treat **each episode as an
independent MultiViewDataset "scene"** (Pattern A) -- which also makes the viewer
``find_indices_for_scene`` routing work, one row in ``start_img_ids`` per episode
frame.

Depth is stored at its NATIVE 256x256 resolution and upsampled (NEAREST) to the
RGB grid here, since ``_apply_crop_and_resize`` requires depth and image to share
H,W.  The stored intrinsics already correspond to the RGB grid, so unprojecting
the upsampled depth is geometrically exact (validated to <1% reprojection error).
"""
import os
import os.path as osp

import h5py
import hdf5plugin  # noqa: F401  (registers Blosc2 with libhdf5 at import)
import numpy as np
from wm_common.data.storage.frames import FrameReader

from worldmirror3.datasets.common.multiview_dataset import MultiViewDataset
from wm_common.data.normals import decode_normal
from worldmirror3.datasets.common.io_utils import load_or_build_cache


# -----------------------------------------------------------------------------
# Per-worker LRU cache of open H5 file handles (mirrors adt_h5 / droid_h5)
# -----------------------------------------------------------------------------
from wm_common.data.storage.handles import H5FileCache


class Xperience_H5_Multi(MultiViewDataset):
    """H5-backed xperience-10m (Ropedia HOMIE) egocentric video loader.

    Args:
        ROOT: directory containing the packed per-episode H5 files
              ``{ROOT}/{scene}_{ep}.h5`` (flat) or ``{ROOT}/{scene}/{ep}.h5``.
        video, max_interval, nvs_sample: same semantics as ADT/DROID loaders.
            ``max_interval`` defaults to 10: at 20 fps a head-mounted device moves
            fast, so a modest stride keeps strong co-visibility between views.
        conf_threshold: invalidate depth pixels whose stored stereo confidence is
            below this (uint8 scale 0..255). Default 51 == the official HOMIE
            ``depth_to_pointcloud`` ``confidence_threshold=0.2`` (0.2*255). This is
            deliberately gentle: an empirical reprojection test shows pixels with
            confidence < ~75 carry 30-42% relative depth error while >= ~75 are
            <1%, but those very-low-confidence pixels are only ~1-2% of the frame
            (most are already removed by the 0-sentinel / far clamp). Raising it to
            ~100 (0.4) trims more but also deletes ~15-25% of CORRECT mid-confidence
            depth, so we follow the official 0.2. Set 0 to disable.
        edge_mask_rtol: depth-edge invalidation tolerance (depth_edge).
            Set to 0 to disable.
        far_clamp_m: runtime far clamp in metres. Default 4.0 to match the
            official HOMIE-toolkit ``depth_to_pointcloud`` far_plane -- passive
            stereo depth grows unreliable past a few metres, so far pixels are
            dropped. The packer keeps depth out to 30 m, so raise this if you
            want more room-scale structure. 0 = no runtime far clamp.
    """

    CACHE_VERSION = 1

    _DEFAULT_VIDEO_PROB = 1.0

    def __init__(
        self,
        *args,
        ROOT,
        video=True,
        max_interval=10,
        nvs_sample=True,
        conf_threshold=51,
        edge_mask_rtol=0.04,
        far_clamp_m=4.0,
        video_prob=None,
        block_shuffle=None,
        fix_interval_prob=None,
        **kwargs,
    ):
        self.ROOT = ROOT
        self.video = video
        self.max_interval = max_interval
        self.nvs_sample = nvs_sample
        self.is_metric = True
        self.conf_threshold = int(conf_threshold)
        self.edge_mask_rtol = float(edge_mask_rtol)
        self.far_clamp_m = float(far_clamp_m)
        self.video_prob = video_prob if video_prob is not None else (1.0 if self.video else 0.5)
        self.block_shuffle = block_shuffle if block_shuffle is not None else -1
        self.fix_interval_prob = fix_interval_prob if fix_interval_prob is not None else (0.9 if self.video else 0.5)

        super().__init__(*args, **kwargs)
        self._load_data()
        self._h5_cache = None  # lazy init per worker

    # ------------------------------------------------------------------ meta
    def _cache_path(self):
        if self.num_views <= 24:
            return osp.join(self.ROOT, f"cached_metadata_xperience_v{self.CACHE_VERSION}.h5")
        return osp.join(
            self.ROOT,
            f"cached_metadata_xperience_v{self.CACHE_VERSION}_{self.num_views}views.h5",
        )

    def _scan_h5_files(self):
        """Find every episode H5 below ``self.ROOT``.

        Supports flat ``{ROOT}/{scene}_{ep}.h5`` and nested
        ``{ROOT}/{scene}/{ep}.h5``.  Returns list[(rel_name, abs_path)].
        """
        out = []
        root_str = self.ROOT.rstrip("/")
        for dirpath, _, files in os.walk(root_str):
            for fn in files:
                if not fn.endswith(".h5"):
                    continue
                if fn.startswith("cached_metadata_"):
                    continue
                abs_p = osp.join(dirpath, fn)
                rel = osp.relpath(abs_p, root_str)
                out.append((rel[:-3], abs_p))  # strip .h5
        out.sort(key=lambda x: x[0])
        return out

    def _load_data(self):
        cache_file = self._cache_path()

        def _load(path):
            with h5py.File(path, "r") as hf:
                self.scenes = list(map(lambda x: x.decode("utf-8"), hf["scenes"][:]))
                self.scene_paths = list(map(lambda x: x.decode("utf-8"), hf["scene_paths"][:]))
                self.sceneids = hf["sceneids"][:]
                self.images = list(map(lambda x: x.decode("utf-8"), hf["images"][:]))
                self.start_img_ids = hf["start_img_ids"][:]
                self.scene_img_list = [
                    np.array(x, dtype=np.int64) for x in hf["scene_img_list"]
                ]

        def _build():
            print(f"[Xperience_H5][Rank 0] Building metadata from H5 files under {self.ROOT}")
            offset = 0
            scenes, scene_paths = [], []
            sceneids, images, start_img_ids, scene_img_list = [], [], [], []
            j = 0
            cut_off = (
                self.num_views
                if not getattr(self, "allow_repeat", False)
                else max(self.num_views // 3, 3)
            )

            all_pairs = self._scan_h5_files()
            for rel_scene, abs_h5 in all_pairs:
                try:
                    with h5py.File(abs_h5, "r", locking=False) as f:
                        n = int(f.attrs["num_frames"])
                except Exception as e:
                    print(f"[Xperience_H5] skip {abs_h5}: {e}")
                    continue
                if n < cut_off:
                    continue

                img_ids = list(np.arange(n) + offset)
                start_ids_ = img_ids[: n - cut_off + 1]

                scenes.append(rel_scene)
                scene_paths.append(abs_h5)
                scene_img_list.append(img_ids)
                sceneids.extend([j] * n)
                images.extend([f"{i:06d}" for i in range(n)])
                start_img_ids.extend(start_ids_)
                offset += n
                j += 1

            self.scenes = scenes
            self.scene_paths = scene_paths
            self.sceneids = np.array(sceneids, dtype=np.int64)
            self.images = images
            self.start_img_ids = np.array(start_img_ids, dtype=np.int64)
            self.scene_img_list = [np.array(x, dtype=np.int64) for x in scene_img_list]

            print(f"[Xperience_H5][Rank 0] kept {len(self.scenes)} episodes "
                  f"({len(self.images)} frames total)")

        load_or_build_cache(
            cache_file, _load, _build, self._write_cache, name="Xperience_H5",
        )

    def _write_cache(self, tmp_path):
        vlen_i64 = h5py.vlen_dtype(np.dtype("int64"))
        str_dt = h5py.string_dtype(encoding="utf-8")
        with h5py.File(tmp_path, "w") as hf:
            hf.create_dataset("scenes", data=np.array(self.scenes, dtype=object), dtype=str_dt, compression="lzf", chunks=True)
            hf.create_dataset("scene_paths", data=np.array(self.scene_paths, dtype=object), dtype=str_dt, compression="lzf", chunks=True)
            hf.create_dataset("sceneids", data=self.sceneids, compression="lzf", chunks=True)
            hf.create_dataset("images", data=np.array(self.images, dtype=object), dtype=str_dt, compression="lzf", chunks=True)
            hf.create_dataset("start_img_ids", data=self.start_img_ids, compression="lzf", chunks=True)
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

    def _fetch_views(self, idx, resolution, rng, num_views):
        start_id = self.start_img_ids[idx]
        scene_id = int(self.sceneids[start_id])
        all_image_ids = self.scene_img_list[scene_id]
        pos, ordered_video = self.extract_view_sequence(
            num_views,
            start_id,
            all_image_ids.tolist(),
            rng,
            max_interval=self.max_interval,
            video_prob=self.video_prob,
            block_shuffle=self.resolve_block_shuffle(self.block_shuffle),
            fix_interval_prob=self.fix_interval_prob,
        )
        image_idxs = np.array(all_image_ids)[pos]

        scene_name = self.scenes[scene_id]
        h5_path = self.scene_paths[scene_id]
        f = self._get_h5(h5_path)

        reader = FrameReader(f)
        K_ds = f["intrinsics"]
        P_ds = f["poses"]
        threshold = self.conf_threshold if f.attrs.get("has_confidence", False) else 0

        views = []
        for view_global_id in image_idxs:
            local_idx = self._local_index(view_global_id, scene_id)

            rgb_image, depthmap, raw = reader.read_raw(
                local_idx, conf_threshold=threshold, far_clamp_m=self.far_clamp_m, edge_rtol=self.edge_mask_rtol
            )
            normal_in = decode_normal(raw) if raw is not None else None
            intrinsics = K_ds[local_idx].astype(np.float32)
            camera_pose = P_ds[local_idx].astype(np.float32)

            rgb_image, depthmap, intrinsics, normal = self._apply_crop_and_resize(
                rgb_image,
                depthmap,
                intrinsics,
                resolution,
                rng=rng,
                info=int(view_global_id),
                normalmap=normal_in,
            )

            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap.astype(np.float32),
                    normals=normal,
                    camera_poses=camera_pose.astype(np.float32),
                    camera_intrs=intrinsics.astype(np.float32),
                    dataset="xperience",
                    label=f"{scene_name}_f{int(view_global_id):07d}",
                    instance=osp.join(h5_path, str(int(view_global_id))),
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
