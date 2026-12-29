"""SpatialBench KITTI Odometry eval loader for dataset_viz.

KITTI Odometry (outdoor driving). SB reader `KittiOdometryReader` inherits
BaseReader with no overrides.
"""

from wm_common.evaluation.data.eval.spatialbench_common import SpatialBenchCommon


class SpatialBenchKittiOdometry(SpatialBenchCommon):
    SOURCE_DATASET = "kitti_odometry"
    Z_FAR = 80.0  # matches SB KittiOdometryReader.DEFAULT_Z_FAR
    DATASET_LABEL = "kitti_odometry"
    # Scene index auto-resolved via SpatialBenchCommon:
    #   spatialbench_scene_indices/kitti_odometry_scenes.json
