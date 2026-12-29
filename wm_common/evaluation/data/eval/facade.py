"""Independent calibrated SpatialBench scene readers and metric metadata."""

from __future__ import annotations
import os
import numpy as np
import torch


def _resolve_gt_mesh_path(pointcloud_root, source_dataset, scene_path):
    """Mirror SpatialBench's ``metrics.get_gt_mesh_path`` conventions but
    without the ``POINTCLOUD_ELIGIBLE_DATASETS`` guard (the caller decides
    eligibility). Returns None if no .ply is found.
    """
    if pointcloud_root is None or scene_path is None:
        return None
    import glob

    parts = str(scene_path).strip("/").split("/")
    if not parts:
        return None
    base = os.path.join(pointcloud_root, source_dataset, parts[0])
    candidates = sorted(glob.glob(os.path.join(base, "**", "*.ply"), recursive=True))
    if source_dataset == "hiroom" and len(parts) > 1:
        matching = [p for p in candidates if parts[1] in os.path.basename(p)]
        if matching:
            candidates = matching
    return candidates[0] if candidates else None


_SOURCE_DATASET_TO_VIZ_CLS = {
    "7scenes": ("spatialbench_sevenscenes", "SpatialBenchSevenScenes"),
    "adt": ("spatialbench_adt", "SpatialBenchADT"),
    "droid": ("spatialbench_droid", "SpatialBenchDROID"),
    "kitti_odometry": ("spatialbench_kitti_odometry", "SpatialBenchKittiOdometry"),
    "nrgbd": ("spatialbench_nrgbd", "SpatialBenchNRGBD"),
    "omniworld": ("spatialbench_omniworld", "SpatialBenchOmniworld"),
    "rlbench": ("spatialbench_rlbench", "SpatialBenchRLBench"),
    "robolab": ("spatialbench_robolab", "SpatialBenchRoboLab"),
    "robotwin": ("spatialbench_robotwin", "SpatialBenchRoboTwin"),
    "ropedia": ("spatialbench_ropedia", "SpatialBenchRopedia"),
    "scannetpp": ("spatialbench_scannetpp", "SpatialBenchScannetpp"),
    "tanks_and_temples": (
        "spatialbench_tanks_and_temples",
        "SpatialBenchTanksAndTemples",
    ),
    "tum": ("spatialbench_tum", "SpatialBenchTUM"),
    "vkitti": ("spatialbench_vkitti", "SpatialBenchVKITTI"),
    "waymo": ("spatialbench_waymo", "SpatialBenchWaymo"),
}
_SOURCE_DATASET_TO_NATIVE_RESOLUTION = {
    "7scenes": (518, 392),
    "adt": (518, 518),
    "droid": (518, 294),
    "kitti_odometry": (518, 154),
    "nrgbd": (518, 392),
    "omniworld": (518, 294),
    "rlbench": (518, 294),
    "robolab": (518, 294),
    "robotwin": (518, 294),
    "ropedia": (518, 518),
    "scannetpp": (518, 378),
    "tanks_and_temples": (518, 378),
    "tum": (518, 392),
    "vkitti": (518, 154),
    "waymo": (518, 350),
}


def _reader(source_dataset: str):
    if source_dataset not in _SOURCE_DATASET_TO_VIZ_CLS:
        raise KeyError(
            f"Unknown source_dataset={source_dataset!r}. Supported: {sorted(_SOURCE_DATASET_TO_VIZ_CLS)}"
        )
    module_name, class_name = _SOURCE_DATASET_TO_VIZ_CLS[source_dataset]
    full_module = f"wm_common.evaluation.data.eval.{module_name}"
    import importlib

    mod = importlib.import_module(full_module)
    return getattr(mod, class_name)


def _iter_source_datasets(source_dataset):
    """Normalise ``source_dataset`` arg into a non-empty list of strings.

    Accepts either a single string (``"7scenes"``) or a list/tuple of
    strings (``["7scenes", "dtu", ...]``). List / tuple support lets a
    single validation dataset entry span multiple SB families, which the
    mixin then aggregates per (dataset_name, scene_id) as usual.
    """
    if isinstance(source_dataset, str):
        families = [source_dataset]
    elif isinstance(source_dataset, (list, tuple)):
        assert len(source_dataset) > 0, "source_dataset list must be non-empty"
        assert all(
            (isinstance(x, str) for x in source_dataset)
        ), f"source_dataset entries must be str, got {source_dataset!r}"
        families = list(source_dataset)
    else:
        raise TypeError(
            f"source_dataset must be str or list[str], got {type(source_dataset).__name__}"
        )
    requested = os.environ.get("SB_VIS_SOURCE_DATASETS", "").strip()
    if requested:
        selected = [item.strip() for item in requested.split(",") if item.strip()]
        unknown = sorted(set(selected) - set(families))
        if unknown:
            raise ValueError(
                f"SB_VIS_SOURCE_DATASETS contains families outside the configured source_dataset list: {unknown}"
            )
        selected_set = set(selected)
        families = [family for family in families if family in selected_set]
        if not families:
            raise ValueError("SB_VIS_SOURCE_DATASETS selected no configured families")
    return families


def _make_datasetviz_class(source_dataset: str):
    """Keep raw camera poses and attach per-scene metric metadata."""
    UpstreamViz = _reader(source_dataset)

    class _SpatialBenchDatasetVizBase(UpstreamViz):
        _sb_dataset_name = None
        _sb_eval_metrics = None
        _sb_depth_alignment = "median"
        _sb_supports_metric_depth = False
        _sb_pointcloud_mesh_root = None
        _sb_force_resolution = None
        _sb_source_dataset = source_dataset

        def _fetch_views(self, idx, resolution, rng, num_views, *args, **kwargs):
            if self._sb_force_resolution is not None:
                force = self._sb_force_resolution
                if isinstance(force, dict):
                    width = int(force["width"])
                    align = int(force.get("align", 16))
                    scene = self.scenes[idx]
                    density = scene.get("tags", {}).get("view_density")
                    image_dir = os.path.join(
                        self.ROOT,
                        density,
                        scene["source_dataset"],
                        scene["scene_path"],
                        "images",
                    )
                    image_names = sorted(
                        (
                            name
                            for name in os.listdir(image_dir)
                            if name.lower().endswith((".png", ".jpg", ".jpeg"))
                        )
                    )
                    if not image_names:
                        raise FileNotFoundError(f"No images in {image_dir}")
                    from PIL import Image

                    with Image.open(os.path.join(image_dir, image_names[0])) as image:
                        orig_w, orig_h = image.size
                    height = int(round(orig_h / orig_w * width / align)) * align
                    resolution = (width, height)
                else:
                    resolution = tuple(force)
                had_override = hasattr(self, "RESOLUTION_OVERRIDE")
                old_override = getattr(self, "RESOLUTION_OVERRIDE", None)
                self.RESOLUTION_OVERRIDE = None
                try:
                    views = super()._fetch_views(
                        idx, resolution, rng, num_views, *args, **kwargs
                    )
                finally:
                    if had_override:
                        self.RESOLUTION_OVERRIDE = old_override
                    else:
                        del self.RESOLUTION_OVERRIDE
            else:
                views = super()._fetch_views(
                    idx, resolution, rng, num_views, *args, **kwargs
                )
            for v in views:
                if "camera_poses" in v:
                    v["_sb_raw_c2w"] = np.asarray(
                        v["camera_poses"], dtype=np.float32
                    ).copy()
            return views

        def __getitem__(self, idx):
            views = super().__getitem__(idx)
            scene = self.scenes[idx]
            scene_id = scene["scene_id"]
            source_dataset_tag = scene.get("source_dataset", self._sb_source_dataset)
            view_density = str(scene.get("tags", {}).get("view_density", ""))
            frame_indices = list(scene.get("frame_indices", []))
            if not frame_indices or len(frame_indices) < len(views):
                frame_indices = list(range(len(views)))
            gt_mesh_path = ""
            if self._sb_pointcloud_mesh_root:
                gt_mesh_path = _resolve_gt_mesh_path(
                    self._sb_pointcloud_mesh_root,
                    source_dataset_tag,
                    scene.get("scene_path"),
                )
                gt_mesh_path = str(gt_mesh_path) if gt_mesh_path else ""
            eval_metrics_csv = ",".join(self._sb_eval_metrics or ())
            for i, view in enumerate(views):
                view["dataset"] = self._sb_dataset_name
                raw_c2w_44 = view.pop("_sb_raw_c2w", None)
                if raw_c2w_44 is None:
                    raw_c2w_44 = np.asarray(view["camera_poses"], dtype=np.float32)
                view["sb_gt_c2w"] = raw_c2w_44[:3, :].astype(np.float32)
                depth_np = view["depthmap"]
                if isinstance(depth_np, torch.Tensor):
                    depth_np = depth_np.detach().cpu().numpy()
                valid_mask_u8 = ((depth_np > 0) & np.isfinite(depth_np)).astype(
                    np.uint8
                )
                view["sb_valid_mask"] = valid_mask_u8
                view["sb_sky_mask"] = np.zeros_like(valid_mask_u8)
                view["sb_has_sky_mask"] = False
                view["sb_scene_id"] = scene_id
                view["sb_source_dataset"] = str(source_dataset_tag)
                native_tags = scene.get("tags", {})
                view["sb_view_density"] = view_density
                view["sb_tag_data_type"] = str(native_tags.get("data_type", "unknown"))
                view["sb_tag_environment"] = str(
                    native_tags.get("environment", "unknown")
                )
                view["sb_tag_dynamics"] = str(native_tags.get("dynamics", "unknown"))
                view["sb_tag_view_type"] = str(native_tags.get("view_type", "unknown"))
                view["sb_frame_index"] = (
                    int(frame_indices[i]) if i < len(frame_indices) else int(i)
                )
                view["sb_eval_metrics_csv"] = eval_metrics_csv
                view["sb_depth_alignment"] = self._sb_depth_alignment
                view["sb_supports_metric_depth"] = bool(self._sb_supports_metric_depth)
                view["sb_gt_mesh_path"] = gt_mesh_path
                for unused_key in (
                    "pts3d",
                    "valid_mask",
                    "valid_mask_from_enhanced_normal",
                    "normalmap",
                    "normals",
                ):
                    view.pop(unused_key, None)
            return views

    return _SpatialBenchDatasetVizBase


class _SpatialBenchDatasetVizFacade:
    """Concatenate the requested families in benchmark order."""

    _sb_dataset_name: str = "spatialbench_dsv"
    _sb_eval_metrics: tuple = ("depth", "tgm", "pose", "trajectory")
    _sb_default_alignment: str = "median"
    _sb_default_supports_metric_depth: bool = False

    def __init__(
        self,
        *args,
        source_dataset,
        ROOT,
        scene_index_path=None,
        density="sparse",
        test_id=None,
        max_scenes=None,
        eval_metrics=None,
        depth_alignment=None,
        supports_metric_depth=None,
        pointcloud_mesh_root=None,
        force_resolution=None,
        spatialbench_root=None,
        **kwargs,
    ):
        if spatialbench_root is not None and ROOT is None:
            ROOT = spatialbench_root
        assert (
            ROOT is not None
        ), "SpatialBench_*_DatasetViz requires ROOT= (SpatialBenchmark root)."
        families = _iter_source_datasets(source_dataset)
        eff_eval_metrics = tuple(eval_metrics or self._sb_eval_metrics)
        eff_alignment = depth_alignment or self._sb_default_alignment
        eff_supports_metric = (
            self._sb_default_supports_metric_depth
            if supports_metric_depth is None
            else bool(supports_metric_depth)
        )
        self._datasets = []
        self._family_list = []
        caller_pinned_resolution = "resolution" in kwargs
        for fam in families:
            SubCls = _make_datasetviz_class(fam)
            fam_kwargs = dict(kwargs)
            if not caller_pinned_resolution:
                native_res = _SOURCE_DATASET_TO_NATIVE_RESOLUTION.get(fam)
                assert (
                    native_res is not None
                ), f"No native resolution registered for source_dataset={fam!r}; add it to _SOURCE_DATASET_TO_NATIVE_RESOLUTION or pass resolution=(W, H) explicitly."
                fam_kwargs["resolution"] = native_res
            fam_ds = SubCls(
                *args,
                ROOT=ROOT,
                scene_index_path=scene_index_path,
                density=density,
                test_id=test_id,
                max_scenes=max_scenes,
                **fam_kwargs,
            )
            fam_ds._sb_dataset_name = self._sb_dataset_name
            fam_ds._sb_eval_metrics = eff_eval_metrics
            fam_ds._sb_depth_alignment = eff_alignment
            fam_ds._sb_supports_metric_depth = eff_supports_metric
            fam_ds._sb_pointcloud_mesh_root = pointcloud_mesh_root
            fam_ds._sb_force_resolution = (
                dict(force_resolution)
                if isinstance(force_resolution, dict)
                else tuple(force_resolution) if force_resolution is not None else None
            )
            self._datasets.append(fam_ds)
            self._family_list.append(fam)
        self._index_map = []
        for fam_i, ds in enumerate(self._datasets):
            for local_i in range(len(ds)):
                self._index_map.append((fam_i, local_i))
        self._sb_task_dataset_name = self._sb_dataset_name

    def scene_keys(self):
        for family, index in self._index_map:
            scene = self._datasets[family].scenes[index]
            yield f"{scene['source_dataset']}/dense/{scene['scene_id']}"

    def __len__(self):
        return len(self._index_map)

    def __getitem__(self, idx):
        if isinstance(idx, (tuple, list, np.ndarray)):
            idx = int(idx[0])
        fam_i, local_i = self._index_map[int(idx)]
        return self._datasets[fam_i][local_i]

    def set_epoch(self, epoch):
        for ds in self._datasets:
            if hasattr(ds, "set_epoch"):
                ds.set_epoch(epoch)

    def __repr__(self):
        parts = ", ".join(
            (
                f"{fam}(N={len(ds)})"
                for fam, ds in zip(self._family_list, self._datasets)
            )
        )
        return f"{type(self).__name__}(dataset={self._sb_dataset_name}, families=[{parts}])"


class SpatialBench_All_DatasetViz(_SpatialBenchDatasetVizFacade):
    """DatasetViz-backed complete suite: depth, TGM, pose, trajectory, pointcloud.

    Semantically identical metric coverage to PointMap_DatasetViz, but carries
    an explicit ``spatialbench_all_dsv`` task name so aggregation presents all
    metric groups rather than the compact pointcloud-only view.
    """

    _sb_dataset_name = "spatialbench_all_dsv"
    _sb_eval_metrics = ("depth", "tgm", "pose", "trajectory", "pointcloud")
