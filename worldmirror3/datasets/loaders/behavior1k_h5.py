"""H5-backed BEHAVIOR-1K (2025-challenge-demos) multi-view loader.

Reads per-episode H5 files produced by
the native H5 packer.

BEHAVIOR-1K is a large OmniGibson (Isaac Sim) benchmark of everyday household
activities in LeRobot v2.1 format (robot R1Pro). Each episode is one continuous
demonstration from THREE cameras -- head (720x720 wide-FoV navigation) + two
wrists (480x480 close-range manipulation). We pack **one H5 per episode holding
all 3 cameras**, grouped per-camera at native resolution (``cam{ci}/``), exactly
like the KITScenes per-camera-dense layout -- so this loader subclasses
``KITScenes_H5_Multi`` and reuses its per-camera scan + temporal/spatial/random
sampling. The two differences from KITScenes:

  * Depth is DENSE ``depth`` (sim GT), not sparse LiDAR ``depth_idx``/``depth_val``.
  * Normal is the precomputed ``normal`` (Depth2Normal GT-derived), not an ENHANCED
    ``moge_normal`` -- so it is NOT badged as enhancement in the viewer.

Poses are a global episode-WORLD c2w (``base_world @ cam_rel``): the robot base
moves during navigation, so per-frame ``cam_rel_poses`` alone is NOT a shared
frame across time. Composing the base world pose (from ``observation.state``) at
pack time yields one consistent world frame per episode -- validated to
0.006-0.013 cross-frame/cross-camera reprojection error (vs 0.07-0.21 without).
Cross-camera and full-episode temporal fusion are therefore geometrically valid.

Sampling (``sample_probs``):
  * 'temporal' : all views from ONE random camera, time-ordered rows.
  * 'random'   : random (camera, row) pairs -> cross-camera + cross-time mix.
  * 'spatial'  : all cameras at a shared source frame (only 3 cams; off by default).
Default probs {'temporal': 0.33, 'random': 0.67} -- cross-camera random weighted 2x.
"""

from wm_common.utils.depth import depth_edge
import numpy as np


import hdf5plugin  # noqa: F401  (must precede h5py for Blosc2 reads)
import h5py  # noqa: F401

from worldmirror3.datasets.loaders.kitscenes_h5 import KITScenes_H5_Multi
from worldmirror3.datasets.common.h5.views import copy_view
from wm_common.data.storage.frames import CorruptRGB, FrameReader


class Behavior1K_H5_Multi(KITScenes_H5_Multi):
    """H5-backed BEHAVIOR-1K episode loader (per-camera-dense, world-frame poses)."""

    CACHE_VERSION = 1
    DATASET_NAME = "behavior1k"
    _CACHE_TAG = "behavior1k_h5"

    # Depth is sim GT dense depth (not sparse LiDAR), so no online edge filter --
    # override the parent's 0.05 default off (0 disables _clean_depth's filter).
    # Far-clamp also disabled: sim GT depth is reliable at all ranges.
    _EDGE_RTOL = 0.0
    _FAR_CLAMP_M = 0.0

    # No split-UUID txt files -> _allowed_uuids returns None (use every H5).
    _SPLIT_POOLS = {}

    # 3 cameras per episode: head, left_wrist, right_wrist. Sampling picks ONE
    # camera per sample and draws views WITHIN it ('temporal'), so a sample never
    # mixes cameras. 'random'/'spatial' (cross-camera) are kept implemented but
    # OFF by default -- flip via the viewer sample_mode toggle if you want the
    # cross-camera fusion (poses share the episode-world frame, so it is valid).
    _DEFAULT_SAMPLE_PROBS = {"temporal": 1.0, "random": 0.0, "spatial": 0.0}

    # Camera index -> name, matching the packer's camera_names order
    # (["left_wrist", "right_wrist", "head"]). ci = index into camera_names.
    _CAM_NAME_BY_CI = {0: "left_wrist", 1: "right_wrist", 2: "head"}

    # Default per-camera sampling weights for the single-camera 'temporal' mode:
    # the head (wide-FoV nav) camera carries most room-scale geometry, so it is
    # weighted far higher than the two close-range wrist cameras (7 : 1.5 : 1.5).
    _DEFAULT_CAMERA_PROBS = {"head": 7.0, "left_wrist": 1.5, "right_wrist": 1.5}

    def __init__(self, ROOT, *args, video=True, max_interval=10, nvs_sample=True,
                 cameras=None, min_frames=None, sample_probs=None, scan_workers=32,
                 edge_mask_rtol=0.0, far_clamp_m=0.0, camera_probs=None,
                 force_camera=None, **kwargs):
        # edge/far cleaning is already applied at pack time; keep runtime knobs off
        # by default so the loaded depth == the depth the stored normal came from.
        self.edge_mask_rtol = float(edge_mask_rtol)
        self.far_clamp_m = float(far_clamp_m)
        # per-camera weights (single-camera temporal mode). force_camera pins one
        # camera name (viewer per-request override); None = weighted random.
        self.camera_probs = dict(camera_probs) if camera_probs else dict(self._DEFAULT_CAMERA_PROBS)
        self.force_camera = force_camera
        super().__init__(
            ROOT, *args, video=video, max_interval=max_interval,
            nvs_sample=nvs_sample, cameras=cameras, min_frames=min_frames,
            sample_probs=sample_probs, scan_workers=scan_workers, **kwargs,
        )

    def _pick_camera(self, scene_id, rng):
        """Pick ONE camera index for this scene by weight (or force_camera)."""
        cams = self.scene_cams[scene_id]  # list[int] camera indices present
        # forced camera (viewer override): use it if present in this scene
        forced = getattr(self, "force_camera", None)
        if forced:
            for ci in cams:
                if self._CAM_NAME_BY_CI.get(ci) == forced:
                    return ci
        # weighted choice among the cameras actually present in this scene
        w = np.array([max(0.0, self.camera_probs.get(self._CAM_NAME_BY_CI.get(ci), 1.0))
                      for ci in cams], dtype=np.float64)
        if w.sum() <= 0:
            w = np.ones(len(cams), dtype=np.float64)
        w = w / w.sum()
        return int(cams[int(rng.choice(len(cams), p=w))])

    def _sample_temporal(self, scene_id, num_views, rng):
        """One camera (weighted / forced), time-ordered rows within it."""
        nrows = self.scene_cam_nrows[scene_id]
        ci = self._pick_camera(scene_id, rng)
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

        readers = {}
        views = []
        for (ci, row) in pairs:
            g = f[f"cam{ci}"]

            if ci not in readers:
                readers[ci] = FrameReader(g)
            try:
                image, depth, normalmap = readers[ci].read(row)
            except CorruptRGB:
                continue
            np.nan_to_num(depth, copy=False, posinf=0, neginf=0)
            if self.far_clamp_m > 0:
                depth[depth > self.far_clamp_m] = 0.0
            if self.edge_mask_rtol > 0:
                depth[depth_edge(depth, rtol=self.edge_mask_rtol)] = 0.0

            intrinsics = g["intrinsics"][row].astype(np.float32).copy()
            camera_pose = g["poses"][row].astype(np.float32).copy()  # c2w world

            try:
                image, depth, intrinsics, normal = self._apply_crop_and_resize(
                    image, depth, intrinsics, resolution, rng=rng,
                    info=(label, ci, row), normalmap=normalmap,
                )
            except Exception:
                continue

            cam_name = g.attrs.get("camera_name", f"cam{ci}")
            views.append(
                dict(
                    img=image,
                    depthmap=depth,
                    normals=normal,
                    camera_poses=camera_pose,
                    camera_intrs=intrinsics,
                    dataset=self.DATASET_NAME,
                    label=label,
                    instance=f"{label}/{cam_name}/{row}",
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
