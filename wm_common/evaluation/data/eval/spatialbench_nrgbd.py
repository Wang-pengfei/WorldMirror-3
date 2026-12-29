"""SpatialBench NRGBD eval loader for dataset_viz.

Neural-RGBD indoor scenes. SB reader `NrgbdReader` inherits BaseReader with
no overrides.
"""

from wm_common.evaluation.data.eval.spatialbench_common import SpatialBenchCommon


class SpatialBenchNRGBD(SpatialBenchCommon):
    SOURCE_DATASET = "nrgbd"
    Z_FAR = 10.0  # matches SB NrgbdReader.DEFAULT_Z_FAR
    DATASET_LABEL = "nrgbd"
    # Scene index auto-resolved via SpatialBenchCommon:
    #   spatialbench_scene_indices/nrgbd_scenes.json
