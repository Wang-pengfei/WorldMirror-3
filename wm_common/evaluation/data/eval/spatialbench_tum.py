"""SpatialBench TUM eval loader for dataset_viz.

TUM RGB-D SLAM sequences (indoor). SB reader `TumReader` inherits BaseReader
with no overrides.
"""

from wm_common.evaluation.data.eval.spatialbench_common import SpatialBenchCommon


class SpatialBenchTUM(SpatialBenchCommon):
    SOURCE_DATASET = "tum"
    Z_FAR = 5.0  # matches SB TumReader.DEFAULT_Z_FAR
    DATASET_LABEL = "tum"
    # Scene index auto-resolved via SpatialBenchCommon:
    #   spatialbench_scene_indices/tum_scenes.json
