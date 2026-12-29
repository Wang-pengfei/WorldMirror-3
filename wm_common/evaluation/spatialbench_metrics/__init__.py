"""SpatialBench metrics grouped by task. Heavy dependencies load on use."""

from .depth import compute_depth_metrics, compute_tgm_metric, lstsq_alignment, median_scale_alignment
from .pointcloud import (
    POINTCLOUD_ELIGIBLE_DATASETS,
    POINTCLOUD_ELIGIBLE_DENSITIES,
    POINTCLOUD_EVAL_PARAMS,
    POINTCLOUD_FUSION_PARAMS,
    compute_pointcloud_metrics,
    fuse_depth_to_pointcloud,
    get_pointcloud_eval_params,
    get_pointcloud_fusion_params,
    should_run_pointcloud_eval,
    unproject_to_pointcloud,
)
from .pose import (
    MIN_GT_RMS_RADIUS,
    cameras_evaluation,
    compute_pose_metrics,
    compute_trajectory_metrics,
    normalize_ate_by_gt_rms_radius,
    procrustes_alignment,
)
