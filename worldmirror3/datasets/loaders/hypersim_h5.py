"""H5-backed HyperSim multi-view loader.

Drop-in replacement for ``HyperSim_Multi`` when
subscenes have been packed by the native H5 packer.

Layout: one H5 per "{scene}/{cam}.h5".
Schema: h5_common standard (rgb JPEG-95, depth f16 metres invalid=0, normal f16,
intrinsics/poses f32, normal_source="depth2normal").

Reproduces the source EXACTLY, including:
  * __len__ == len(start_img_ids) * 10  and  idx //= 10 in _fetch_views
  * optional pose_sort=True (the viewer enables it): the MST covisibility sort
    reads per-candidate poses/depth/intrinsics -- here from the H5, not files --
    so the selected view order is identical.
  * extract_view_sequence(..., block_shuffle=16)
"""
import os
import os.path as osp

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

from wm_common.data.storage.frames import read_frame
from worldmirror3.datasets.common.multiview_dataset import MultiViewDataset
from worldmirror3.datasets.common.pose_sequence import sort_poses_by_mst
from worldmirror3.datasets.common.io_utils import load_or_build_cache
from wm_common.data.storage.handles import H5FileCache


class HyperSim_H5_Multi(MultiViewDataset):
    """H5-backed HyperSim.  Drop-in replacement for HyperSim_Multi."""

    CACHE_VERSION = 1
    _DEFAULT_VIDEO_PROB = 1.0  # video=True case; else 0.5 (see __init__)

    def __init__(self, *args, split, ROOT, video=False, max_interval=1,
                 pose_sort=False, nvs_sample=True,
                 iou_threshold=0.5, depth_subsample=8, depth_percentile=90.0,
                 depth_tol=0.1, sort_method="mst", dist_weight_alpha=0.0,
                 video_prob=None, block_shuffle=None, fix_interval_prob=None,
                 **kwargs):
        self.ROOT = ROOT
        self.video = video
        self.is_metric = True
        self.max_interval = max_interval
        self.pose_sort = pose_sort
        self.nvs_sample = nvs_sample
        self.iou_threshold = iou_threshold
        self.depth_subsample = depth_subsample
        self.depth_percentile = depth_percentile
        self.depth_tol = depth_tol
        self.sort_method = sort_method
        self.dist_weight_alpha = dist_weight_alpha
        self.video_prob = video_prob if video_prob is not None else (1.0 if self.video else 0.5)
        self.block_shuffle = block_shuffle if block_shuffle is not None else 16
        self.fix_interval_prob = fix_interval_prob if fix_interval_prob is not None else (0.9 if self.video else 0.5)
        super().__init__(*args, **kwargs)
        self.split = split
        self._load_data()
        self._h5_cache = None

    def _cache_path(self):
        nv = f"_{self.num_views}views" + ("_repeat" if self.allow_repeat else "")
        return osp.join(self.ROOT, f"cached_metadata_hypersim_h5_v{self.CACHE_VERSION}_{self.split}{nv}.h5")

    def _scan_subscenes(self):
        """[(sub_rel, abs_h5)] mirroring source: sorted(scene)/sorted(cam)."""
        out = []
        scenes = sorted(d for d in os.listdir(self.ROOT) if osp.isdir(osp.join(self.ROOT, d)))
        for scene in scenes:
            sdir = osp.join(self.ROOT, scene)
            subs = sorted(f[:-3] for f in os.listdir(sdir) if f.endswith(".h5"))
            for sub in subs:
                out.append((f"{scene}/{sub}", osp.join(sdir, sub + ".h5")))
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

        def _build():
            offset = 0
            scenes, sceneids, images, scene_img_list, start_img_ids = [], [], [], [], []
            j = 0
            for sub_rel, h5p in self._scan_subscenes():
                try:
                    with h5py.File(h5p, "r", locking=False) as f:
                        num_imgs = int(f.attrs["num_frames"])
                        frame_names = [
                            x.decode("utf-8") if isinstance(x, bytes) else str(x)
                            for x in f["frame_names"][:]
                        ]
                except Exception as e:
                    print(f"[HyperSim_H5] skip {h5p}: {e}")
                    continue
                cut_off = self.num_views if not self.allow_repeat else max(self.num_views // 3, 3)
                if num_imgs < cut_off:
                    continue
                img_ids = list(np.arange(num_imgs, dtype=np.int64) + offset)
                start_ids_ = img_ids[: num_imgs - cut_off + 1]
                scenes.append(sub_rel)
                scene_img_list.append(np.array(img_ids, dtype=np.int64))
                sceneids.extend([j] * num_imgs)
                images.extend(frame_names)
                start_img_ids.extend(start_ids_)
                offset += num_imgs
                j += 1

            self.scenes = scenes
            self.sceneids = np.array(sceneids, dtype=np.int64)
            self.images = images
            self.scene_img_list = [np.array(x, dtype=np.int64) for x in scene_img_list]
            self.start_img_ids = np.array(start_img_ids, dtype=np.int64)

        load_or_build_cache(cache_file, _load, _build, self._write_cache,
                            name="HyperSim_H5")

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
        return len(self.start_img_ids) * 10

    def get_image_num(self):
        return len(self.images)

    def _get_h5_for_scene(self, scene_id):
        if self._h5_cache is None:
            self._h5_cache = H5FileCache(max_open=8, libver="latest", swmr=False)
        h5_path = osp.join(self.ROOT, self.scenes[scene_id] + ".h5")
        return self._h5_cache.get(h5_path)

    def _local_index(self, view_global_id, scene_id):
        return int(view_global_id) - int(self.scene_img_list[scene_id][0])

    def _load_pose(self, view_idx):
        scene_id = self.sceneids[view_idx]
        f = self._get_h5_for_scene(scene_id)
        return f["poses"][self._local_index(view_idx, scene_id)].astype(np.float32)

    def _fetch_views(self, idx, resolution, rng, num_views, *args, **kwargs):
        idx = idx // 10
        start_id = self.start_img_ids[idx]
        scene_id = self.sceneids[start_id]
        all_image_ids = self.scene_img_list[scene_id]

        if self.pose_sort:
            candidate_ids = all_image_ids.tolist()
            poses = [self._load_pose(i) for i in candidate_ids]
            start_pos_in_candidates = candidate_ids.index(start_id)

            depthmaps_list, intrinsics_list = [], []
            for i in candidate_ids:
                sid_i = self.sceneids[i]
                f_i = self._get_h5_for_scene(sid_i)
                li = self._local_index(i, sid_i)
                dm = f_i["depth"][li].astype(np.float32)
                dm = np.nan_to_num(dm, nan=0, posinf=0, neginf=0)
                intr = f_i["intrinsics"][li].astype(np.float32)
                depthmaps_list.append(dm)
                intrinsics_list.append(intr)

            tsp_order = sort_poses_by_mst(
                poses, depthmaps=depthmaps_list, intrinsics=intrinsics_list,
                start=start_pos_in_candidates, iou_threshold=self.iou_threshold,
                depth_subsample=self.depth_subsample, depth_percentile=self.depth_percentile,
                depth_tol=self.depth_tol, method=self.sort_method,
                dist_weight_alpha=self.dist_weight_alpha,
            )
            if len(tsp_order) < num_views:
                sorted_image_ids = candidate_ids
                sorted_start_id = start_id
            else:
                sorted_image_ids = [candidate_ids[i] for i in tsp_order]
                sorted_start_id = sorted_image_ids[0]
        else:
            sorted_image_ids = all_image_ids.tolist()
            sorted_start_id = start_id

        pos, ordered_video = self.extract_view_sequence(
            num_views, sorted_start_id, sorted_image_ids, rng,
            max_interval=self.max_interval,
            video_prob=self.video_prob,
            fix_interval_prob=self.fix_interval_prob,
            block_shuffle=self.resolve_block_shuffle(self.block_shuffle),
        )
        image_idxs = [sorted_image_ids[p] for p in pos]

        views = []
        for view_idx in image_idxs:
            scene_id = self.sceneids[view_idx]
            scene_rel = self.scenes[scene_id]
            scene_dir = osp.join(self.ROOT, scene_rel)
            f = self._get_h5_for_scene(scene_id)
            li = self._local_index(view_idx, scene_id)

            rgb_image, depthmap, normal = read_frame(f, li)
            intrinsics = f["intrinsics"][li].astype(np.float32)
            camera_pose = f["poses"][li].astype(np.float32)

            rgb_path = self.images[view_idx]
            rgb_image, depthmap, intrinsics, normal = self._apply_crop_and_resize(
                rgb_image, depthmap, intrinsics, resolution, rng=rng, info=view_idx,
                normalmap=normal,
            )

            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap.astype(np.float32),
                    normals=normal,
                    camera_poses=camera_pose.astype(np.float32),
                    camera_intrs=intrinsics.astype(np.float32),
                    dataset="hypersim",
                    label=scene_rel + "_" + rgb_path,
                    instance=osp.join(scene_dir, rgb_path),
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
