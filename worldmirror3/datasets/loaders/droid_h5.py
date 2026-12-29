"""H5-backed DROID + OmniWorld-DROID multi-view loader.

Reads per-(scene, camera) H5 files produced by
the native H5 packer.

Layout expected (one H5 per camera; 1-3 cameras per scene):
    {ROOT}/{lab}/{success|failure}/{date}/{scene_dir_name}/{cam_serial}.h5

Each H5 carries:
    attrs: num_frames, height, width, dataset_name="droid", format_version,
           lab, scene_id, cam_serial, cam_role ("wrist"|"ext1"|"ext2"),
           fps, source_uuid, baseline_m, has_robot_mask, meta_json
    rgb           vlen[uint8]            JPEG-90 bytes per frame
    depth         float16 [N, H, W]      metres, 0 = invalid
    intrinsics    float32 [N, 3, 3]
    poses         float32 [N, 4, 4]      c2w, OpenCV cam, robot-base world
    robot_mask    uint8   [N, H, W]      1 = robot/manipulated object
    frame_indices int32   [N]

We treat **each (scene, cam_serial) pair as an independent "scene"** for
``MultiViewDataset``.  This fits the data:
    * The wrist camera moves with the gripper -> a real video sequence.
    * The two ext cameras are physically static -> the c2w is constant
      across frames; the only thing varying is the depth (because objects /
      gripper move).  After ``cam_align=True`` (per-sample first-frame
      anchoring) their poses become identity for every frame, which is fine
      for self-supervised geometric losses on the manipulated objects.

By default we *exclude* the static-pose ext cameras from training to avoid
degenerate trivial-cam-motion supervision; pass ``cam_roles=("wrist","ext1","ext2")``
to enable the static views (useful for cross-view consistency objectives).
"""
from wm_common.utils.depth import depth_edge
import os
import os.path as osp

import h5py
import hdf5plugin  # noqa: F401  (registers Blosc2 with libhdf5 at import)
import numpy as np

from worldmirror3.datasets.common.multiview_dataset import MultiViewDataset
from wm_common.data.storage.frames import FrameReader
from worldmirror3.datasets.common.io_utils import load_or_build_cache


# -----------------------------------------------------------------------------
# Per-worker LRU cache of open H5 file handles (mirrors adt_h5.py / dl3dv_h5.py)
# -----------------------------------------------------------------------------
from wm_common.data.storage.handles import H5FileCache
VALID_ROLES = ("wrist", "ext1", "ext2")


class DROID_H5_Multi(MultiViewDataset):
    """H5-backed DROID + OmniWorld-DROID loader.

    Args:
        ROOT: directory containing the packed tree
              ``{ROOT}/{lab}/{status}/{date}/{scene_dir}/{cam_serial}.h5``.
        cam_roles: tuple of role names to keep. Default ``("wrist",)`` since
                   the two ext cameras are static-pose (no camera motion);
                   pass ``("wrist","ext1","ext2")`` to use them too.
        video, max_interval, nvs_sample: same semantics as ASE/ADT loaders.
        apply_robot_mask: when True, set depth to 0 within the robot mask so
                   the manipulated arm/object does not corrupt geometry loss.
                   The original RGB is preserved (training framework consumes
                   the depth invalidation directly). Default False: the arm
                   depth is valid signal and only needs masking for cross-frame
                   /multi-view static-geometry consistency (the arm is dynamic,
                   not low-quality). Enable it for fusion/consistency tasks; keep
                   it off for per-frame depth/normal supervision. The robot_mask
                   is always stored in the H5, so this toggle is lossless.
        edge_mask_rtol: depth-edge invalidation tolerance, see
                   ``depth_edge``. Set to 0 to disable.
        far_clamp_m: runtime far clamp in metres (mirrors xperience_h5). Depth
                   pixels beyond this range are set to 0 (invalid). DROID depth
                   comes from the short-baseline ZED passive stereo, which grows
                   unreliable a few metres out, so far background pixels are
                   dropped to avoid poisoning the geometry loss. Default 10.0
                   keeps room-scale structure while cutting gross far outliers;
                   lower it (e.g. 4-6) for a more aggressive clamp. 0 disables.
    """

    CACHE_VERSION = 2
    _DEFAULT_VIDEO_PROB = 1.0  # video=True case; else 0.5 (see __init__)

    def __init__(
        self,
        *args,
        ROOT,
        cam_roles=("wrist", "ext1", "ext2"),
        video=True,
        max_interval=3,
        nvs_sample=True,
        apply_robot_mask=False,
        edge_mask_rtol=0.05,
        far_clamp_m=1.5,
        video_prob=None,
        block_shuffle=None,
        fix_interval_prob=None,
        **kwargs,
    ):
        self.ROOT = ROOT
        self.cam_roles = tuple(r for r in cam_roles if r in VALID_ROLES)
        if not self.cam_roles:
            raise ValueError(f"cam_roles must be subset of {VALID_ROLES}")
        self.video = video
        self.max_interval = max_interval
        self.nvs_sample = nvs_sample
        self.is_metric = True
        self.apply_robot_mask = bool(apply_robot_mask)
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
        roles_tag = "_".join(self.cam_roles)
        if self.num_views <= 24:
            return osp.join(
                self.ROOT,
                f"cached_metadata_droid_v{self.CACHE_VERSION}_{roles_tag}.h5",
            )
        return osp.join(
            self.ROOT,
            f"cached_metadata_droid_v{self.CACHE_VERSION}_{roles_tag}_{self.num_views}views.h5",
        )

    def _scan_h5_files(self):
        """Recursively find every {cam_serial}.h5 below self.ROOT.

        Supports BOTH layouts:
          * nested:  ``{ROOT}/{lab}/{status}/{date}/{scene_dir}/{serial}.h5``
                     -> rel_scene = the full relative path (minus .h5)
          * flat:    ``{ROOT}/{lab}_{status}_{date}_{scene}_{role}_{serial}.h5``
                     -> rel_scene = the filename stem
        Returns list[(rel_scene, abs_h5_path)].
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
                # Accept flat files (rel has no separators) and nested files
                # (lab/status/date/scene/serial.h5 -> >=4 separators). Reject
                # anything in-between (likely a partial/garbage tree).
                nsep = rel.count(os.sep)
                if 0 < nsep < 4:
                    continue
                out.append((rel[:-3], abs_p))  # strip .h5
        out.sort(key=lambda x: x[0])
        return out

    def _load_data(self):
        cache_file = self._cache_path()

        def _load(path):
            with h5py.File(path, "r") as hf:
                self.scenes = list(map(lambda x: x.decode("utf-8"), hf["scenes"][:]))
                self.scene_paths = list(map(lambda x: x.decode("utf-8"), hf["scene_paths"][:]))
                self.scene_roles = list(map(lambda x: x.decode("utf-8"), hf["scene_roles"][:]))
                self.sceneids = hf["sceneids"][:]
                self.images = list(map(lambda x: x.decode("utf-8"), hf["images"][:]))
                self.start_img_ids = hf["start_img_ids"][:]
                self.scene_img_list = [
                    np.array(x, dtype=np.int64) for x in hf["scene_img_list"]
                ]

        def _build():
            offset = 0
            scenes, scene_paths, scene_roles = [], [], []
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
                        role = f.attrs["cam_role"]
                        if isinstance(role, bytes):
                            role = role.decode("utf-8")
                except Exception as e:
                    print(f"[DROID_H5] skip {abs_h5}: {e}")
                    continue
                if role not in self.cam_roles:
                    continue
                if n < cut_off:
                    continue

                img_ids = list(np.arange(n) + offset)
                start_ids_ = img_ids[: n - cut_off + 1]

                scenes.append(rel_scene)
                scene_paths.append(abs_h5)
                scene_roles.append(role)
                scene_img_list.append(img_ids)
                sceneids.extend([j] * n)
                images.extend([f"{role}_{i:05d}" for i in range(n)])
                start_img_ids.extend(start_ids_)
                offset += n
                j += 1

            self.scenes = scenes
            self.scene_paths = scene_paths
            self.scene_roles = scene_roles
            self.sceneids = np.array(sceneids, dtype=np.int64)
            self.images = images
            self.start_img_ids = np.array(start_img_ids, dtype=np.int64)
            self.scene_img_list = [np.array(x, dtype=np.int64) for x in scene_img_list]

            print(f"[DROID_H5][Rank 0] kept {len(self.scenes)} (scene, cam) pairs "
                  f"covering roles={sorted(set(self.scene_roles))}")

        def _save(tmp_path):
            vlen_i64 = h5py.vlen_dtype(np.dtype("int64"))
            str_dt = h5py.string_dtype(encoding="utf-8")
            with h5py.File(tmp_path, "w") as hf:
                hf.create_dataset("scenes", data=np.array(self.scenes, dtype=object), dtype=str_dt, compression="lzf", chunks=True)
                hf.create_dataset("scene_paths", data=np.array(self.scene_paths, dtype=object), dtype=str_dt, compression="lzf", chunks=True)
                hf.create_dataset("scene_roles", data=np.array(self.scene_roles, dtype=object), dtype=str_dt, compression="lzf", chunks=True)
                hf.create_dataset("sceneids", data=self.sceneids, compression="lzf", chunks=True)
                hf.create_dataset("images", data=np.array(self.images, dtype=object), dtype=str_dt, compression="lzf", chunks=True)
                hf.create_dataset("start_img_ids", data=self.start_img_ids, compression="lzf", chunks=True)
                ds = hf.create_dataset("scene_img_list", (len(self.scene_img_list),), dtype=vlen_i64)
                for i, arr in enumerate(self.scene_img_list):
                    ds[i] = arr

        load_or_build_cache(cache_file, _load, _build, _save, name="DROID_H5")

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
            fix_interval_prob=self.fix_interval_prob,
            block_shuffle=self.resolve_block_shuffle(self.block_shuffle),
        )
        image_idxs = np.array(all_image_ids)[pos]

        scene_name = self.scenes[scene_id]
        h5_path = self.scene_paths[scene_id]
        role = self.scene_roles[scene_id]
        f = self._get_h5(h5_path)

        reader = FrameReader(f)
        K_ds = f["intrinsics"]
        P_ds = f["poses"]
        has_mask = bool(f.attrs.get("has_robot_mask", False))
        mask_ds = f["robot_mask"] if (has_mask and "robot_mask" in f) else None
        # Pre-computed normal (format_version>=2). When present we read it back
        # and pass normalmap= into _apply_crop_and_resize, skipping the online
        # Depth2Normal compute. The packer baked it from the SAME cleaned depth
        # (nan_to_num + depth_edge(rtol=0.1), robot_mask OFF) this loader uses by
        # default. Absent -> legacy file: fall back to the online compute.

        views = []
        for view_global_id in image_idxs:
            local_idx = self._local_index(view_global_id, scene_id)

            rgb_image, depthmap, stored_normal = reader.read(local_idx)
            depthmap = np.nan_to_num(depthmap, nan=0.0, posinf=0.0, neginf=0.0)

            # Optional: drop pixels covered by the robot mask
            if self.apply_robot_mask and mask_ds is not None:
                rmask = mask_ds[local_idx]
                depthmap[rmask > 0] = 0.0

            # Far clamp: short-baseline ZED stereo depth is unreliable past a few
            # metres, so drop far background pixels (mirrors xperience_h5).
            if self.far_clamp_m > 0:
                depthmap[depthmap > self.far_clamp_m] = 0.0

            # Edge invalidation (matches ASE / ADT)
            if self.edge_mask_rtol > 0:
                edge_mask = depth_edge(depthmap, rtol=self.edge_mask_rtol)
                depthmap[edge_mask] = 0.0

            intrinsics = K_ds[local_idx].astype(np.float32)
            camera_pose = P_ds[local_idx].astype(np.float32)

            rgb_image, depthmap, intrinsics, normal = self._apply_crop_and_resize(
                rgb_image,
                depthmap,
                intrinsics,
                resolution,
                rng=rng,
                info=int(view_global_id),
                normalmap=stored_normal,
            )

            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap.astype(np.float32),
                    normals=normal,
                    camera_poses=camera_pose.astype(np.float32),
                    camera_intrs=intrinsics.astype(np.float32),
                    dataset="droid",
                    label=f"{scene_name}_f{int(view_global_id):07d}_{role}",
                    instance=osp.join(h5_path, str(int(view_global_id))),
                    is_metric=self.is_metric,
                    is_video=ordered_video,
                    nvs_sample=self.nvs_sample,
                    scale_norm=True,
                    cam_align=True,
                    # NOTE: cam_role is folded into `label` above; do NOT emit it
                    # as a separate view key -- it is droid-only and breaks
                    # default_collate on mixed batches (KeyError: 'cam_role').
                    # Keep the view dict schema uniform across all datasets.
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
