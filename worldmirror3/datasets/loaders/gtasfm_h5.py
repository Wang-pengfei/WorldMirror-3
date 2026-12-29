"""H5-backed GTA-SfM multi-view loader.

Drop-in replacement for `GTASfM_Multi` when the
dataset has been packed by
the native H5 packer.

Layout expected (one H5 per sub-scene)::

    {ROOT}/<scene>/<sub_scene>.h5
        attrs:
            dataset_name="gtasfm", format_version=...,
            num_frames=N, height_rgb, width_rgb, height_depth, width_depth,
            rgb_jpeg_quality, is_metric=True, edge_filter_applied=False,
            sky_sentinel="zero", depth_unit="meter",
            invalid_sentinel="zero", depth_density="dense"
        datasets:
            frame_names   str[N]
            rgb           vlen[uint8]   JPEG bytes
            depth_clean   f16[N,H,W]    metric metres (0 = sky/invalid)
            intrinsics    f32[N,3,3]
            poses         f32[N,4,4]    c2w (OpenCV)

Camera convention: OpenCV c2w (already in pack output).
Indexing & view-sequence semantics mirror GTASfM_Multi exactly.
"""
import os
import os.path as osp

import h5py
import hdf5plugin  # noqa: F401  (registers Blosc2)
import numpy as np

from worldmirror3.datasets.common.multiview_dataset import MultiViewDataset
from wm_common.data.storage.frames import CorruptRGB, FrameReader
from worldmirror3.datasets.common.io_utils import load_or_build_cache


# -----------------------------------------------------------------------------
from wm_common.data.storage.handles import H5FileCache


class GTASfM_H5_Multi(MultiViewDataset):
    """H5-backed GTA-SfM loader.  Drop-in replacement for GTASfM_Multi.

    Args:
        ROOT: H5 root.
        split: passed through (kept for API parity).  Cache file is per-split.
    """

    _DEFAULT_VIDEO_PROB = 0.5  # call previously relied on function default 0.5

    def __init__(self, *args, split, ROOT, video_prob=None, block_shuffle=None,
                 fix_interval_prob=None, max_interval=None, **kwargs):
        self.ROOT = ROOT
        self.video = True
        self.is_metric = True
        # Direct parent is MultiViewDataset (which does NOT accept max_interval
        # as a kwarg), so we consume ``max_interval`` here rather than letting
        # it flow into ``super().__init__`` — fall back to the hard-coded 4 the
        # loader was originally shipped with when the yaml doesn't set one.
        self.max_interval = 4 if max_interval is None else int(max_interval)
        self.video_prob = video_prob if video_prob is not None else self._DEFAULT_VIDEO_PROB
        self.block_shuffle = block_shuffle if block_shuffle is not None else 16
        self.fix_interval_prob = fix_interval_prob if fix_interval_prob is not None else 0.5
        super().__init__(*args, **kwargs)
        self.split = split

        self._load_data()
        self._h5_cache = None  # lazy init per worker

    # ------------------------------------------------------------------ meta
    def _cache_path(self):
        if self.num_views <= 24:
            return osp.join(
                self.ROOT, f"cached_metadata_gtasfm_h5_{self.split}.h5"
            )
        return osp.join(
            self.ROOT,
            f"cached_metadata_gtasfm_h5_{self.split}_{self.num_views}views.h5",
        )

    def _load_data(self):
        cache_file = self._cache_path()

        def _load(path):
            with h5py.File(path, "r") as hf:
                self.scenes = [
                    s.decode("utf-8") if isinstance(s, bytes) else str(s)
                    for s in hf["scenes"][:]
                ]
                self.sceneids = hf["sceneids"][:].astype(np.int64)
                self.images = [
                    s.decode("utf-8") if isinstance(s, bytes) else str(s)
                    for s in hf["images"][:]
                ]
                self.start_img_ids = hf["start_img_ids"][:].astype(np.int64)
                self.scene_img_list = [
                    np.array(x, dtype=np.int64)
                    for x in hf["scene_img_list"]
                ]

        load_or_build_cache(
            cache_file, _load, self._scan_h5_root, self._save_cache,
            name="GTASfM_H5",
        )

    def _scan_h5_root(self):
        """Walk {ROOT}/<scene>/<sub_scene>.h5 -- read attrs only."""
        offset = 0
        scenes = []
        sceneids = []
        images = []
        start_img_ids = []
        scene_img_list = []
        j = 0

        cut_off = (
            self.num_views
            if not self.allow_repeat
            else max(self.num_views // 3, 3)
        )

        for scene in sorted(os.listdir(self.ROOT)):
            if scene.startswith("_") or scene.startswith("cached_metadata"):
                continue
            scene_dir = osp.join(self.ROOT, scene)
            if not osp.isdir(scene_dir):
                continue
            for fname in sorted(os.listdir(scene_dir)):
                if not fname.endswith(".h5"):
                    continue
                sub_name = fname[:-3]
                h5_path = osp.join(scene_dir, fname)
                try:
                    with h5py.File(h5_path, "r", locking=False) as f:
                        n = int(f.attrs.get("num_frames",
                                            f["intrinsics"].shape[0]))
                        frame_names = [
                            x.decode("utf-8") if isinstance(x, bytes) else str(x)
                            for x in f["frame_names"][:]
                        ]
                except Exception as e:
                    print(f"[GTASfM_H5] skip {h5_path}: {e}")
                    continue

                if n < cut_off:
                    print(f"[GTASfM_H5] skip {scene}/{sub_name}: "
                          f"frames={n} < cut_off={cut_off}")
                    continue

                # Mirror original layout: scenes[i] = "<scene>/<sub_scene>".
                scene_rel = osp.join(scene, sub_name)
                img_ids = list(np.arange(n, dtype=np.int64) + offset)
                start_ids_ = img_ids[: n - cut_off + 1]

                scenes.append(scene_rel)
                scene_img_list.append(np.array(img_ids, dtype=np.int64))
                sceneids.extend([j] * n)
                # Original images list contained "<stem>_rgb.png".  Preserve
                # that semantic so .replace("_rgb.png", "_depth.npy") still
                # produces a usable string for logging if needed; H5 reads
                # use the `frame_names` index directly.
                images.extend([fn + "_rgb.png" for fn in frame_names])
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
                "scene_img_list",
                (len(self.scene_img_list),),
                dtype=vlen_i64,
            )
            for i, arr in enumerate(self.scene_img_list):
                ds[i] = arr

    # ------------------------------------------------------------------ api
    def __len__(self):
        # Mirror original: ``len(start_img_ids) * 10``
        return len(self.start_img_ids) * 10

    def get_image_num(self):
        return len(self.images)

    # ------------------------------------------------------------------ runtime
    def _get_h5(self, path):
        if self._h5_cache is None:
            self._h5_cache = H5FileCache(max_open=8, libver="latest", swmr=False)
        return self._h5_cache.get(path)

    def _local_index(self, view_global_id, scene_id):
        first_global = int(self.scene_img_list[scene_id][0])
        return int(view_global_id) - first_global

    def _fetch_views(self, idx, resolution, rng, num_views, *args, **kwargs):
        idx = idx // 10
        start_id = int(self.start_img_ids[idx])
        scene_id = int(self.sceneids[start_id])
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

        scene_rel = self.scenes[scene_id]                 # "<scene>/<sub>"
        h5_path = osp.join(self.ROOT, scene_rel + ".h5")
        f = self._get_h5(h5_path)

        reader = FrameReader(f)
        K_ds = f["intrinsics"]
        P_ds = f["poses"]
        # v2 pack stores a precomputed depth2normal (uint8). When present, read +
        # decode it and pass normalmap=... into _apply_crop_and_resize so the stored
        # normal is cropped/resized identically to the online path (2.43x faster, no
        # per-view Depth2Normal). Absent (legacy v1 H5) -> normalmap=None (online).

        views = []
        for view_global_id in image_idxs:
            local_idx = self._local_index(view_global_id, scene_id)

            try:
                rgb_image, depthmap, normal_in = reader.read(local_idx)
            except CorruptRGB:
                continue
            # Pack already replicated loader cleanup (sky -> 0); be defensive.
            depthmap = np.nan_to_num(depthmap, nan=0.0, posinf=0.0, neginf=0.0)
            depthmap[depthmap < 0] = 0.0

            intrinsics = K_ds[local_idx].astype(np.float32)
            camera_pose = P_ds[local_idx].astype(np.float32)

            if normal_in is not None:
                normal_in[depthmap <= 0] = 0

            rgb_image, depthmap, intrinsics, normal = self._apply_crop_and_resize(
                rgb_image, depthmap, intrinsics, resolution, rng=rng,
                info=int(view_global_id), normalmap=normal_in,
            )

            rgb_basename = self.images[int(view_global_id)]
            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap.astype(np.float32),
                    normals=normal,
                    camera_poses=camera_pose.astype(np.float32),
                    camera_intrs=intrinsics.astype(np.float32),
                    dataset="gtasfm",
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
