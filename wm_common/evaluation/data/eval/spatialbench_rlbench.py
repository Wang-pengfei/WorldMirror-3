"""SpatialBench RLBench eval loader for dataset_viz.

RLBench robotic manipulation (indoor, PyRep sim). SB reader `RLBenchReader`
inherits BaseReader with no overrides -- but SB's `BaseReader.read_scene`
main loop applies a PyRep-flip step whenever `meta.pyrep_flip` is present.
The common base's `_read_frame_sb` honours that field, so this loader is
still a one-liner.
"""

from wm_common.evaluation.data.eval.spatialbench_common import SpatialBenchCommon


class SpatialBenchRLBench(SpatialBenchCommon):
    SOURCE_DATASET = "rlbench"
    Z_FAR = 3.0  # matches SB RLBenchReader.DEFAULT_Z_FAR
    DATASET_LABEL = "rlbench"
    # Scene index auto-resolved via SpatialBenchCommon:
    #   spatialbench_scene_indices/rlbench_scenes.json
