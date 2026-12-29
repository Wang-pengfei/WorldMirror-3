"""SpatialBench DROID eval loader for dataset_viz.

DROID-SLAM outdoor+indoor stereo captures; SB reader `DroidReader` inherits
BaseReader with no overrides (only DEFAULT_RESOLUTION/DEFAULT_Z_FAR).
"""

from wm_common.evaluation.data.eval.spatialbench_common import SpatialBenchCommon


class SpatialBenchDROID(SpatialBenchCommon):
    SOURCE_DATASET = "droid"
    Z_FAR = 1.0  # matches SB DroidReader.DEFAULT_Z_FAR
    DATASET_LABEL = "droid"
    # Scene index auto-resolved via SpatialBenchCommon:
    #   spatialbench_scene_indices/droid_scenes.json
