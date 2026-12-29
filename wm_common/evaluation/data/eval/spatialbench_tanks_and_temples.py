"""SpatialBench Tanks and Temples eval loader for dataset_viz.

Tanks and Temples multi-view stereo benchmark (outdoor + indoor). SB reader
`TanksAndTemplesReader` inherits BaseReader with no overrides.
"""

from wm_common.evaluation.data.eval.spatialbench_common import SpatialBenchCommon


class SpatialBenchTanksAndTemples(SpatialBenchCommon):
    SOURCE_DATASET = "tanks_and_temples"
    Z_FAR = 30.0  # matches SB TanksAndTemplesReader.DEFAULT_Z_FAR
    DATASET_LABEL = "tanks_and_temples"
    # Scene index auto-resolved via SpatialBenchCommon:
    #   spatialbench_scene_indices/tanks_and_temples_scenes.json
