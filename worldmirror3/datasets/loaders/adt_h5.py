"""H5-backed Aria Digital Twin (ADT) multi-view loader.

Reads per-sequence H5 files produced by the native H5 packer
(``format_version >= 2``).

Layout expected (one H5 per sequence):
    {ROOT}/{sequence_name}.h5

Each H5 file is written by the native H5 packer and contains:
    attrs:
        num_frames, height, width, dataset_name="adt", format_version,
        scene, serial, fps, has_synthetic, meta_json
    rgb_real        vlen[uint8]            JPEG-90 bytes (always present)
    rgb_synthetic   vlen[uint8]            JPEG-90 bytes (only if has_synthetic)
    depth           float16 [N, H, W]      meters, 0=invalid (already z-depth)
    intrinsics      float32 [N, 3, 3]      pinhole (post fisheye->pinhole + cw90)
    poses           float32 [N, 4, 4]      c2w in ADT scene frame, OpenCV
    timestamps_ns   int64   [N]
    frame_names     vlen str               "{src_frame_idx:07d}"

``rgb_src`` selector (default "real"):
    "real":      always read JPEG from rgb_real
    "synthetic": always read JPEG from rgb_synthetic (falls back to real if
                 a particular scene has no synthetic stream)
    "random":    50/50 per ``_fetch_views`` call -- the views in one sample
                 all share the same source to avoid mixing domains within a
                 single multi-view tuple.

The viewer can switch the RGB source on-the-fly by simply setting
``dataset.rgb_src = "synthetic"``; no reload needed.

Compatible with the rest of the codebase that treats ``images[i]`` as a
basename: we register ``f"{frame_name}.jpg"`` for each frame.

Legacy ``format_version == 1`` files (single ``rgb`` dataset, no
``has_synthetic`` attribute) are still readable but only expose real RGB.
"""
from wm_common.data.storage.frames import clean_depth
import os
import os.path as osp

import h5py
import hdf5plugin  # noqa: F401  (registers Blosc2 with libhdf5 at import)
import numpy as np

from worldmirror3.datasets.common.multiview_dataset import MultiViewDataset
from wm_common.data.storage.frames import FrameReader
from worldmirror3.datasets.common.io_utils import load_or_build_cache


VALID_RGB_SRC = ("real", "synthetic", "random")


# -----------------------------------------------------------------------------
# Per-worker LRU cache of open H5 file handles (mirrors dl3dv_h5.py)
# -----------------------------------------------------------------------------
from wm_common.data.storage.handles import H5FileCache


class ADT_H5_Multi(MultiViewDataset):
    """H5-backed ADT loader.

    Args:
        ROOT: path to a directory containing one ``.h5`` per sequence.
        rgb_src: "real" | "synthetic" | "random". See module docstring.
        video, max_interval, nvs_sample: same semantics as ASE_Multi.
        edge_mask_rtol: kept for signature compat; depth has no edge mask applied.
    """

    # Bump whenever the on-disk metadata schema changes.
    CACHE_VERSION = 3
    _DEFAULT_VIDEO_PROB = 1.0  # video=True case; else 0.5 (see __init__)

    def __init__(
        self,
        *args,
        ROOT,
        video=True,
        max_interval=4,
        nvs_sample=True,
        edge_mask_rtol=0.1,
        rgb_src="synthetic",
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
        self.edge_mask_rtol = float(edge_mask_rtol)
        self.video_prob = video_prob if video_prob is not None else (1.0 if self.video else 0.5)
        self.block_shuffle = block_shuffle if block_shuffle is not None else -1
        self.fix_interval_prob = fix_interval_prob if fix_interval_prob is not None else (0.9 if self.video else 0.5)

        if rgb_src not in VALID_RGB_SRC:
            raise ValueError(
                f"rgb_src={rgb_src!r} must be one of {VALID_RGB_SRC}"
            )
        self.rgb_src = rgb_src

        super().__init__(*args, **kwargs)

        self._load_data()
        self._h5_cache = None  # lazy init per worker process

    # ------------------------------------------------------------------ meta
    def _cache_path(self):
        if self.num_views <= 24:
            return osp.join(
                self.ROOT, f"cached_metadata_adt_v{self.CACHE_VERSION}.h5"
            )
        return osp.join(
            self.ROOT,
            f"cached_metadata_adt_v{self.CACHE_VERSION}_{self.num_views}views.h5",
        )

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
                self.scene_has_synthetic = list(map(bool, hf["scene_has_synthetic"][:]))

        def _build():
            offset = 0
            scenes, sceneids, images, scene_img_list, start_img_ids = [], [], [], [], []
            scene_has_synthetic = []
            j = 0
            cut_off = (
                self.num_views
                if not getattr(self, "allow_repeat", False)
                else max(self.num_views // 3, 3)
            )

            all_files = sorted(
                f for f in os.listdir(self.ROOT)
                if f.endswith(".h5") and not f.startswith("cached_metadata_")
            )
            for fname in all_files:
                scene_name = fname[:-3]
                h5_path = osp.join(self.ROOT, fname)
                try:
                    with h5py.File(h5_path, "r", locking=False) as f:
                        n = int(f.attrs["num_frames"])
                        frame_names = [
                            x.decode("utf-8") if isinstance(x, bytes) else str(x)
                            for x in f["frame_names"][:]
                        ]
                        # Detect availability of synthetic RGB. format_version
                        # >= 2 sets the attr explicitly; older files only have
                        # the legacy "rgb" dataset (no synthetic).
                        if "has_synthetic" in f.attrs:
                            has_syn = bool(f.attrs["has_synthetic"])
                        else:
                            has_syn = "rgb_synthetic" in f
                except Exception as e:
                    print(f"[ADT_H5] skip {h5_path}: {e}")
                    continue
                if n < cut_off:
                    continue

                img_ids = list(np.arange(n) + offset)
                start_ids_ = img_ids[: n - cut_off + 1]

                scenes.append(scene_name)
                scene_has_synthetic.append(has_syn)
                scene_img_list.append(img_ids)
                sceneids.extend([j] * n)
                images.extend([fn + ".jpg" for fn in frame_names])
                start_img_ids.extend(start_ids_)
                offset += n
                j += 1

            self.scenes = scenes
            self.scene_has_synthetic = scene_has_synthetic
            self.sceneids = np.array(sceneids, dtype=np.int64)
            self.images = images
            self.start_img_ids = np.array(start_img_ids, dtype=np.int64)
            self.scene_img_list = [np.array(x, dtype=np.int64) for x in scene_img_list]

            print(
                f"[ADT_H5][Rank 0] kept {len(self.scenes)} scenes "
                f"({sum(self.scene_has_synthetic)} have synthetic RGB)"
            )

        def _save(tmp_path):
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
                    "scene_has_synthetic",
                    data=np.array(self.scene_has_synthetic, dtype=np.uint8),
                    compression="lzf",
                    chunks=True,
                )
                hf.create_dataset("sceneids", data=self.sceneids, compression="lzf", chunks=True)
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

        load_or_build_cache(cache_file, _load, _build, _save, name="ADT_H5")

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

    def _resolve_rgb_dataset_name(self, scene_id, rng):
        """Pick which RGB dataset to read for this fetch.

        Returns ``(dataset_key, used_src)``; ``dataset_key`` is one of
        ``"rgb_real"``, ``"rgb_synthetic"``, or the legacy ``"rgb"`` (for
        format_version == 1 files that only carry real RGB).
        """
        has_syn = self.scene_has_synthetic[scene_id]
        src = self.rgb_src
        if src == "random":
            src = "synthetic" if (has_syn and rng.random() < 0.5) else "real"
        if src == "synthetic" and has_syn:
            return "rgb_synthetic", "synthetic"
        # Fallback / "real": prefer the new rgb_real dataset; legacy files
        # only have a single "rgb" dataset.
        return None, "real"  # caller will probe rgb_real / rgb in that order

    def _fetch_views(self, idx, resolution, rng, num_views):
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

        scene_name = self.scenes[scene_id]
        h5_path = osp.join(self.ROOT, scene_name + ".h5")
        f = self._get_h5(h5_path)

        # Resolve the RGB dataset to read from. Falls back gracefully across
        # format_version 1 (single "rgb") and 2+ ("rgb_real"/"rgb_synthetic").
        rgb_key, used_src = self._resolve_rgb_dataset_name(scene_id, rng)
        if rgb_key is None:
            rgb_key = "rgb_real" if "rgb_real" in f else "rgb"
        reader = FrameReader(f, rgb_key=rgb_key)
        K_ds = f["intrinsics"]
        P_ds = f["poses"]
        # Pre-computed uint8 normal (format_version >= 3). Older H5 lack it and
        # fall back to on-the-fly Depth2Normal inside _apply_crop_and_resize.

        views = []
        for view_global_id in image_idxs:
            local_idx = self._local_index(view_global_id, scene_id)

            # JPEG bytes -> RGB
            rgb_image, depthmap, normal_in = reader.read(local_idx)
            depthmap = np.nan_to_num(depthmap, nan=0.0, posinf=0.0, neginf=0.0)
            # edge mask + far clamp (mirrors ase.py: invalid where depth jumps
            # at object/background boundaries or exceeds 20 m)
            clean_depth(depthmap, self.edge_mask_rtol, 20)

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

            rgb_basename = self.images[int(view_global_id)]
            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap.astype(np.float32),
                    normals=normal,
                    camera_poses=camera_pose.astype(np.float32),
                    camera_intrs=intrinsics.astype(np.float32),
                    dataset="adt",
                    label=scene_name + "_" + rgb_basename + f"_{used_src}",
                    instance=osp.join(h5_path, rgb_basename),
                    is_metric=self.is_metric,
                    is_video=ordered_video,
                    nvs_sample=self.nvs_sample,
                    scale_norm=True,
                    cam_align=True,
                    # NOTE: rgb_src (real/synthetic) is already encoded in `label`
                    # above; do NOT emit it as a separate view key -- it is
                    # adt-only and breaks default_collate on mixed batches
                    # (KeyError: 'rgb_src'). Keep the view dict schema uniform
                    # across all datasets.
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
