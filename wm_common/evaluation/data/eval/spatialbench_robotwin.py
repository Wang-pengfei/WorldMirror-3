"""SpatialBench RoboTwin eval loader for dataset_viz.

RoboTwin robotic manipulation. SB reader `RoboTwinReader` inherits BaseReader
with no overrides.
"""

from wm_common.evaluation.data.eval.spatialbench_common import SpatialBenchCommon


class SpatialBenchRoboTwin(SpatialBenchCommon):
    SOURCE_DATASET = "robotwin"
    Z_FAR = 3.0  # matches SB RoboTwinReader.DEFAULT_Z_FAR
    DATASET_LABEL = "robotwin"
    # Scene index auto-resolved via SpatialBenchCommon:
    #   spatialbench_scene_indices/robotwin_scenes.json
