"""H5-backed TartanAir (v1/v2) multi-view loader.

Drop-in replacement for ``TartanAir_Multi`` when
the sequences have been packed by
the native H5 packer.

Layout expected (one H5 per sequence):
    {ROOT}/{scene}/{mode}/{seq}.h5

Each H5 carries (h5_common standard schema, format_version=1):
    attrs: num_frames, height, width, dataset_name="TartanAir",
           format_version, normal_source="depth2normal", scene_rel, frame_names
    rgb        vlen[uint8]     JPEG-90 bytes
    depth      float16 [N,H,W] metres, sky=-1, invalid=0 (cleaned at pack time)
    normal     float16 [N,H,W,3] surface normal (pre-computed from native depth
               with the SAME Depth2Normal the base class uses) -> passed as
               normalmap= so _apply_crop_and_resize skips the per-call compute.
    intrinsics float32 [N,3,3]
    poses      float32 [N,4,4] c2w (OpenCV)

Metadata (scenes / sceneids / scene_img_list / start_img_ids) is rebuilt in the
SAME order as the source loader so view selection is identical for every idx.
"""
import os
import os.path as osp

import h5py
import hdf5plugin  # noqa: F401  (registers Blosc2 with libhdf5 BEFORE h5py)
import numpy as np

from wm_common.data.storage.frames import FrameReader
from worldmirror3.datasets.common.multiview_dataset import MultiViewDataset
from worldmirror3.datasets.common.io_utils import load_or_build_cache


# -----------------------------------------------------------------------------
# Per-worker LRU cache of open H5 file handles (mirrors dl3dv_h5.py)
# -----------------------------------------------------------------------------
from wm_common.data.storage.handles import H5FileCache


class TartanAir_H5_Multi(MultiViewDataset):
    """H5-backed TartanAir loader.  Drop-in replacement for TartanAir_Multi."""

    CACHE_VERSION = 1
    _DEFAULT_VIDEO_PROB = 1.0

    def __init__(self, ROOT, video=True, max_interval=20, nvs_sample=True,
                 *args, video_prob=None, block_shuffle=None,
                 fix_interval_prob=None, **kwargs):
        self.ROOT = ROOT
        self.video = video
        self.max_interval = max_interval
        self.nvs_sample = nvs_sample
        self.is_metric = True
        super().__init__(*args, **kwargs)
        self.video_prob = video_prob if video_prob is not None else (1.0 if self.video else 0.8)
        self.block_shuffle = block_shuffle if block_shuffle is not None else 16
        self.fix_interval_prob = fix_interval_prob if fix_interval_prob is not None else (0.9 if self.video else 0.8)
        self._load_data()
        self._h5_cache = None  # lazy init per worker

    # ------------------------------------------------------------------ meta
    def _cache_path(self):
        _sk = self._skip_cache_tag()
        if self.num_views <= 24:
            return osp.join(self.ROOT, f"cached_metadata_tartanair_h5_v{self.CACHE_VERSION}{_sk}.h5")
        return osp.join(
            self.ROOT,
            f"cached_metadata_tartanair_h5_v{self.CACHE_VERSION}_{self.num_views}views{_sk}.h5",
        )

    def _scan_h5_files(self):
        """Return [(scene_rel, abs_h5)] sorted to mirror the source walk order:
        sorted(scene)/{Easy,Hard|easy,hard}/sorted(seq)."""
        mode_list = ["Easy", "Hard"] if "v2" not in self.ROOT else ["easy", "hard"]
        out = []
        scene_dirs = sorted(
            d for d in os.listdir(self.ROOT)
            if osp.isdir(osp.join(self.ROOT, d))
        )
        for scene in scene_dirs:
            for mode in mode_list:
                mode_dir = osp.join(self.ROOT, scene, mode)
                if not osp.isdir(mode_dir):
                    continue
                seqs = sorted(
                    f[:-3] for f in os.listdir(mode_dir) if f.endswith(".h5")
                )
                for seq in seqs:
                    rel = f"{scene}/{mode}/{seq}"
                    out.append((rel, osp.join(mode_dir, seq + ".h5")))
        return out

    def _load_data(self):
        cache_file = self._cache_path()

        def _load(path):
            with h5py.File(path, "r") as hf:
                self.scenes = [s.decode("utf-8") for s in hf["scenes"][:]]
                self.sceneids = hf["sceneids"][:].astype(np.int64)
                self.images = [s.decode("utf-8") for s in hf["images"][:]]
                self.start_img_ids = hf["start_img_ids"][:].astype(np.int64)
                self.scene_img_list = [np.array(x, dtype=np.int64) for x in hf["scene_img_list"]]

        load_or_build_cache(
            cache_file,
            _load,
            self._build_metadata,
            self._write_cache,
            name="TartanAir_H5",
        )

    def _build_metadata(self):
        """Build Pattern-A metadata, reproducing TartanAir_Multi._build_metadata
        order. cut_off skip matches the source so start_img_ids is identical."""
        pairs = self._scan_h5_files()
        offset = 0
        scenes, sceneids, images, scene_img_list, start_img_ids = [], [], [], [], []
        j = 0
        for scene_rel, abs_h5 in pairs:
            if self._is_scene_skipped(scene_rel):
                continue
            try:
                with h5py.File(abs_h5, "r", locking=False) as f:
                    num_imgs = int(f.attrs["num_frames"])
                    frame_names = [
                        x.decode("utf-8") if isinstance(x, bytes) else str(x)
                        for x in f["frame_names"][:]
                    ]
            except Exception as e:
                print(f"[TartanAir_H5] skip {abs_h5}: {e}")
                continue

            cut_off = (
                self.num_views
                if not self.allow_repeat
                else max(self.num_views // 3, 3)
            )
            if num_imgs < cut_off:
                continue

            img_ids = list(np.arange(num_imgs, dtype=np.int64) + offset)
            start_ids_ = img_ids[: num_imgs - cut_off + 1]

            scenes.append(scene_rel)
            scene_img_list.append(np.array(img_ids, dtype=np.int64))
            sceneids.extend([j] * num_imgs)
            images.extend(frame_names)
            start_img_ids.extend(start_ids_)
            offset += num_imgs
            j += 1

        self.scenes = scenes
        self.sceneids = np.array(sceneids, dtype=np.int64)
        self.images = images
        self.start_img_ids = np.array(start_img_ids, dtype=np.int64)
        self.scene_img_list = [np.array(x, dtype=np.int64) for x in scene_img_list]
        print(f"[TartanAir_H5] {len(self.scenes)} sequences, {offset} frames, "
              f"{len(self.start_img_ids)} start positions")

    def _write_cache(self, tmp_path):
        vlen_i64 = h5py.vlen_dtype(np.dtype("int64"))
        str_dt = h5py.string_dtype(encoding="utf-8")
        with h5py.File(tmp_path, "w") as hf:
            hf.create_dataset("scenes", data=np.array(self.scenes, dtype=object),
                              dtype=str_dt, compression="lzf", chunks=True)
            hf.create_dataset("sceneids", data=self.sceneids, compression="lzf", chunks=True)
            hf.create_dataset("images", data=np.array(self.images, dtype=object),
                              dtype=str_dt, compression="lzf", chunks=True)
            hf.create_dataset("start_img_ids", data=self.start_img_ids,
                              compression="lzf", chunks=True)
            ds = hf.create_dataset("scene_img_list", (len(self.scene_img_list),), dtype=vlen_i64)
            for i, arr in enumerate(self.scene_img_list):
                ds[i] = arr

    def __len__(self):
        return len(self.start_img_ids)

    def get_image_num(self):
        return len(self.images)

    def get_stats(self):
        return f"{len(self)} groups of views"

    # ------------------------------------------------------------------ runtime
    def _get_h5(self, h5_path):
        if self._h5_cache is None:
            self._h5_cache = H5FileCache(max_open=8, libver="latest", swmr=False)
        return self._h5_cache.get(h5_path)

    def _local_index(self, view_global_id, scene_id):
        first_global = int(self.scene_img_list[scene_id][0])
        return int(view_global_id) - first_global

    def _fetch_views(self, idx, resolution, rng, num_views):
        # Phase 1: select views (UNCHANGED vs source -- preserves all randomness)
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

        scene_rel = self.scenes[scene_id]
        h5_path = osp.join(self.ROOT, scene_rel + ".h5")
        f = self._get_h5(h5_path)
        reader = FrameReader(f)
        K_ds = f["intrinsics"]
        P_ds = f["poses"]
        # source label/instance use the spliced scene_dir; rebuild it for parity
        scene_dir = "/".join(self.ROOT.split("/")[:3] + scene_rel.split("/"))

        views = []
        for view_global_id in image_idxs:
            local_idx = self._local_index(view_global_id, scene_id)

            image, depthmap, normal = reader.read(local_idx)
            intrinsics = K_ds[local_idx].astype(np.float32)
            camera_pose = P_ds[local_idx].astype(np.float32)

            image, depthmap, intrinsics, normal = self._apply_crop_and_resize(
                image, depthmap, intrinsics, resolution, rng,
                info=(scene_dir, self.images[int(view_global_id)] + "_rgb.png"),
                normalmap=normal,
            )

            img_name = self.images[int(view_global_id)] + "_rgb.png"
            views.append(
                dict(
                    img=image,
                    depthmap=depthmap,
                    normals=normal,
                    camera_poses=camera_pose,
                    camera_intrs=intrinsics,
                    dataset="TartanAir",
                    label=scene_dir,
                    is_metric=self.is_metric,
                    instance=osp.join(scene_dir, img_name),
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
