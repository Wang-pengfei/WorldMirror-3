"""SpatialBench ADT eval loader for dataset_viz.

Aria Digital Twin (indoor, egocentric AR/VR). SB reader `AdtReader` inherits
BaseReader with no overrides.
"""

from wm_common.evaluation.data.eval.spatialbench_common import SpatialBenchCommon


class SpatialBenchADT(SpatialBenchCommon):
    SOURCE_DATASET = "adt"
    Z_FAR = 10.0  # matches SB AdtReader.DEFAULT_Z_FAR
    DATASET_LABEL = "adt"
    # Scene index auto-resolved via SpatialBenchCommon:
    #   spatialbench_scene_indices/adt_scenes.json
