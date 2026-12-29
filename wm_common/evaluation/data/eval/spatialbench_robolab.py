"""SpatialBench RoboLab eval loader for dataset_viz.

RoboLab robotic manipulation. SB reader `RoboLabReader` inherits BaseReader
with no overrides.
"""

from wm_common.evaluation.data.eval.spatialbench_common import SpatialBenchCommon


class SpatialBenchRoboLab(SpatialBenchCommon):
    SOURCE_DATASET = "robolab"
    Z_FAR = 3.0  # matches SB RoboLabReader.DEFAULT_Z_FAR
    DATASET_LABEL = "robolab"
    # Scene index auto-resolved via SpatialBenchCommon:
    #   spatialbench_scene_indices/robolab_scenes.json
