"""Shared calibrated reader for the released Dense SpatialBench families."""

import json
import os.path as osp
import sys

import numpy as np
import PIL.Image

sys.path.append(osp.join(osp.dirname(__file__), "..", ".."))
from wm_common.evaluation.data.multiview_dataset import MultiViewDataset

# Shared decoding and normalization retain the original benchmark math.
from wm_common.evaluation.data.eval.spatialbench_io import (  # noqa: E402
    normalize_gt_poses_sb_style,
    _prepare_scene_paths_sb,
    _read_frame_sb,
)


# Bundled copy of SpatialBench/benchmark/scene_indices/, colocated with the
# SB loaders. Loaders no longer hard-code absolute paths into someone's
# personal SpatialBench checkout; callers who need a different set can
# still override via the ``scene_index_path`` __init__ kwarg.
BUNDLED_SCENE_INDEX_DIR = osp.join(osp.dirname(__file__), "spatialbench_scene_indices")


def resolve_bundled_scene_index(source_dataset: str) -> str:
    """Return the bundled scene-index JSON path for a given SB dataset name.

    Uses ``<source_dataset>_scenes.json`` inside :data:`BUNDLED_SCENE_INDEX_DIR`.
    The mapping is direct because every loader's ``SOURCE_DATASET`` value
    already matches the corresponding SB filename stem (e.g.
    ``SpatialBenchSevenScenes.SOURCE_DATASET == "7scenes"`` <->
    ``7scenes_scenes.json``).
    """
    return osp.join(BUNDLED_SCENE_INDEX_DIR, "all_scenes.json")


class SpatialBenchCommon(MultiViewDataset):
    """Generic loader for SpatialBench dumps whose SB-side reader has no
    subclass-specific behaviour.

    Subclass responsibilities:
      * SOURCE_DATASET:       matches `source_dataset` in the scene index and
                              the second-level directory name on disk (e.g.
                              "<ROOT>/<density>/<SOURCE_DATASET>/<scene_path>").
      * Z_FAR:                per-dataset z_far in meters (matches SB
                              reader.DEFAULT_Z_FAR).
      * DATASET_LABEL:        string used as view["dataset"] (usually equal
                              to SOURCE_DATASET; separated so the dataset-viz
                              side can label a dump differently from its SB
                              provenance if needed).

    Optional class attributes:
      * DEFAULT_SCENE_INDEX:  absolute path to a JSON scene index. When
                              None (the default), the loader resolves to
                              the bundled copy at
                              ``BUNDLED_SCENE_INDEX_DIR/<SOURCE_DATASET>_scenes.json``.
                              Set this only when a subclass ships its own
                              scene index outside the bundled directory.
      * USE_DEPTH_MASKS:      whether to zero-out depth where depth_masks==0.
      * USE_ALIASING_MASKS:   whether to zero-out depth where aliasing_masks==0.
      * CONF_THRESHOLD:       ropedia-style conf mask threshold (unused for
                              datasets without conf_masks).

    Init kwargs:
      * scene_index_path:     explicit override. Highest priority; wins over
                              both ``DEFAULT_SCENE_INDEX`` and the bundled
                              fallback. Pass this from the viewer/eval side
                              (e.g. via a paths.yaml key) to point at a
                              different scene-index file at runtime.
    """

    SOURCE_DATASET: str = None
    Z_FAR: float = None
    DEFAULT_SCENE_INDEX: str = None
    DATASET_LABEL: str = None

    USE_DEPTH_MASKS: bool = True
    USE_ALIASING_MASKS: bool = True
    CONF_THRESHOLD: float = 0.3

    # Dynamic-resolution override (Omniworld / Lingbot only). When set to a
    # dict like ``{"width": 518, "align": 14}``, `_fetch_views` will replace
    # the caller-supplied ``resolution`` with a value derived from the first
    # frame's original (W, H) so the aspect ratio is preserved:
    #     target_h = round(orig_H / orig_W * width / align) * align
    # None (default) keeps the existing behaviour: whatever ``resolution``
    # was passed in from the dataset_viz caller is used verbatim, so every
    # already-migrated loader is unaffected.
    RESOLUTION_OVERRIDE = None

    def __init__(
        self,
        *args,
        ROOT,
        scene_index_path=None,
        density="sparse",
        test_id=None,
        max_scenes=None,
        **kwargs,
    ):
        assert (
            self.SOURCE_DATASET is not None
        ), f"{type(self).__name__} must set SOURCE_DATASET"
        assert self.Z_FAR is not None, f"{type(self).__name__} must set Z_FAR"
        assert (
            self.DATASET_LABEL is not None
        ), f"{type(self).__name__} must set DATASET_LABEL"

        self.ROOT = ROOT
        super().__init__(*args, **kwargs)

        # Resolve scene index with a 3-level fallback:
        #   1. explicit kwarg   (highest priority; runtime override)
        #   2. DEFAULT_SCENE_INDEX class attr  (subclass-declared override)
        #   3. bundled JSON at spatialbench_scene_indices/<SOURCE_DATASET>_scenes.json
        # The third level is what removes the previous hard-coded absolute
        # paths into someone's SpatialBench checkout.
        if scene_index_path is None:
            scene_index_path = self.DEFAULT_SCENE_INDEX
        if scene_index_path is None:
            scene_index_path = resolve_bundled_scene_index(self.SOURCE_DATASET)
        assert osp.exists(
            scene_index_path
        ), f"[{type(self).__name__}] scene_index not found: {scene_index_path}"
        with open(scene_index_path, "r") as f:
            scenes_all = json.load(f)

        # Keep only rows matching this dataset (defensive; scene indices are
        # usually already single-dataset).
        scenes_all = [
            s for s in scenes_all if s.get("source_dataset") == self.SOURCE_DATASET
        ]

        # Filter by density tag.
        self.density = density
        if density is not None:
            scenes_all = [
                s
                for s in scenes_all
                if s.get("tags", {}).get("view_density") == density
            ]

        if test_id is not None:
            wanted = (
                set(test_id) if isinstance(test_id, (list, tuple, set)) else {test_id}
            )
            scenes_all = [s for s in scenes_all if s.get("scene_id") in wanted]

        if max_scenes is not None:
            scenes_all = scenes_all[: int(max_scenes)]

        self.scenes = scenes_all
        self.scene_list = [s["scene_id"] for s in self.scenes]
        # scene_sequences: viewer requires a same-length list; content is
        # ignored beyond `len()` calls, so any placeholder of the right size
        # works.
        self.scene_sequences = list(self.scene_list)

        # Viewer compatibility (bp_universal.find_indices_for_scene ETH3D
        # branch): sequence_list + metadata dict is the fast path -> returns
        # [scene_idx] for each scene. metadata values are inspected only via
        # len() for the sidebar's "total image count", so we hand back the
        # entry's frame_indices as a placeholder.
        self.sequence_list = list(self.scene_list)
        self.metadata = {
            s["scene_id"]: list(s.get("frame_indices", [])) for s in self.scenes
        }

        assert len(self.scenes) > 0, (
            f"[{type(self).__name__}] No scenes after filtering "
            f"(density={density!r}, test_id={test_id!r})."
        )
        print(
            f"[{type(self).__name__}] loaded {len(self.scenes)} scenes "
            f"(density={density!r}, ROOT={ROOT})"
        )

    def __len__(self):
        return len(self.scenes)

    # ------------------------------------------------------------------ helpers
    def _scene_dir(self, scene):
        """Return the on-disk directory for a scene entry.

        SB pre-splits data by density: ``<ROOT>/<density>/<dataset>/<scene_path>``.
        Honour the tag on the scene, not self.density, so a mixed-density run
        (density=None) still routes each scene to the right subtree.
        """
        density = scene.get("tags", {}).get("view_density")
        assert (
            density is not None
        ), f"scene {scene.get('scene_id')!r} missing tags.view_density"
        return osp.join(
            self.ROOT, density, scene["source_dataset"], scene["scene_path"]
        )

    def _resolve_resolution(self, peek_image_path, fallback):
        """Compute (target_W, target_H) when ``RESOLUTION_OVERRIDE`` is set.

        Mirrors SB `BaseReader._compute_resolution`'s dict branch: read the
        first frame's original (W, H) and derive the aspect-preserving target
        aligned to ``align`` (typically the ViT patch size, 14). If the
        override is a plain (W, H) tuple/list, honour it verbatim. If it is
        None or malformed, return ``fallback`` (the caller-supplied
        resolution). Called only when RESOLUTION_OVERRIDE is not None.
        """
        ov = self.RESOLUTION_OVERRIDE
        if ov is None:
            return fallback
        if isinstance(ov, (list, tuple)):
            return tuple(ov)
        if isinstance(ov, dict) and "width" in ov:
            with PIL.Image.open(peek_image_path) as img:
                orig_W, orig_H = img.size
            align = int(ov.get("align", 16))
            target_w = int(ov["width"])
            target_h = int(round(orig_H / orig_W * target_w / align)) * align
            return (target_w, target_h)
        return fallback

    def _postprocess_depth(self, depth, meta, frame_idx):
        """Optional per-frame depth post-processing hook.

        Default: identity. Subclasses (e.g. Ropedia) may override to run
        percentile-based outlier filtering. Called AFTER SB mask/z_far/sky
        filtering but BEFORE dataset_viz's crop-and-resize, so a subclass
        sees the exact same depth values as SB `_postprocess` would.
        """
        return depth

    # ------------------------------------------------------------------ core
    def _fetch_views(self, idx, resolution, rng: np.random.Generator, *args, **kwargs):
        scene = self.scenes[idx]
        scene_id = scene["scene_id"]
        scene_dir = self._scene_dir(scene)

        (
            rgb_paths,
            depth_paths,
            pose_paths,
            shared_K,
            per_frame_K_paths,
            depth_mask_paths,
            aliasing_mask_paths,
            sky_mask_paths,
            conf_mask_paths,
            meta,
            depth_format,
            has_depth,
            has_pose,
            flip_by_basename,
        ) = _prepare_scene_paths_sb(scene_dir)
        assert rgb_paths, f"No images in {scene_dir}/images"

        # Dynamic-resolution override: opt-in per subclass. When RESOLUTION_OVERRIDE
        # is None (default for all pre-existing loaders), keep the caller-supplied
        # resolution verbatim. When it is a dict, derive an aspect-preserving
        # (target_W, target_H) from the first frame's original size so the SB
        # deterministic_resize equivalent (crop_image_depthmap + rescale) sees
        # the same target the SB reader would produce. This matches SB
        # BaseReader._compute_resolution's dict branch.
        if self.RESOLUTION_OVERRIDE is not None:
            resolution = self._resolve_resolution(rgb_paths[0], resolution)

        N = len(rgb_paths)
        views = []
        # Forward iteration so views[0] is the lexicographically smallest
        # frame -- matches SB `BenchmarkDataset` positional index 0 (== the
        # frame SB adapters call "frame 0" when computing gt_w2c_norm).
        for i in range(N):
            rgb, depth, K, c2w, impath = _read_frame_sb(
                i,
                rgb_paths,
                depth_paths,
                pose_paths,
                shared_K,
                per_frame_K_paths,
                depth_mask_paths,
                aliasing_mask_paths,
                sky_mask_paths,
                conf_mask_paths,
                meta,
                depth_format,
                has_depth,
                has_pose,
                z_far=self.Z_FAR,
                conf_threshold=self.CONF_THRESHOLD,
                use_depth_masks=self.USE_DEPTH_MASKS,
                use_aliasing_masks=self.USE_ALIASING_MASKS,
                flip_by_basename=flip_by_basename,
            )

            # Optional per-frame depth post-processing hook (default no-op).
            # Ropedia uses this to run threshold_depth_map(max_percentile=80),
            # matching SB `RopediaReader._postprocess`. All other datasets
            # inherit the base no-op and are unchanged.
            depth = self._postprocess_depth(depth, meta, i)

            # dataset_viz-side crop & resize (main-point-centred, updates K).
            rgb, depth, K = self._apply_crop_and_resize(
                rgb,
                depth,
                K,
                resolution,
                rng=rng,
                info=impath,
                depth2normal=False,
            )

            views.append(
                dict(
                    img=rgb,
                    depthmap=depth,
                    camera_poses=c2w,
                    camera_intrs=K,
                    dataset=self.DATASET_LABEL,
                    label=osp.join(scene_id, osp.basename(impath)),
                    instance=impath,
                    nvs_sample=False,
                    scale_norm=False,
                    # cam_align=True: MultiViewDataset pins views[0] to identity so
                    # dataset_viz's viewer sees a consistent world frame. This is
                    # a rigid SE3 left-multiply; every SB metric is invariant to
                    # it (pose uses pairwise inv(T_i)@T_j; trajectory uses Umeyama
                    # sim3; pointcloud uses procrustes sim3 for scale; depth uses
                    # median/lstsq alignment). Callers who need the exact SB
                    # gt_w2c_norm call `normalize_gt_poses_sb_style(views)`.
                    cam_align=True,
                )
            )

        # Do NOT permanently mutate camera_poses / depthmap: SB metric paths
        # for depth / trajectory / pointcloud all require the ORIGINAL
        # magnetic-disk c2w + meter depth. Only pose racc/tacc/auc uses the
        # SB normalization, and that is exposed via the static helper below.
        return views

    normalize_gt_poses_sb_style = staticmethod(normalize_gt_poses_sb_style)
