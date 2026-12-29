"""SpatialBench Waymo eval loader for dataset_viz.

Waymo Open Dataset (outdoor driving). SB reader `WaymoReader` inherits
BaseReader with no overrides. Depth ships as EXR float32; already covered
by the shared _decode_depth.
"""

from wm_common.evaluation.data.eval.spatialbench_common import SpatialBenchCommon


class SpatialBenchWaymo(SpatialBenchCommon):
    SOURCE_DATASET = "waymo"
    Z_FAR = 50.0  # matches SB WaymoReader.DEFAULT_Z_FAR
    DATASET_LABEL = "waymo"
    # Scene index auto-resolved via SpatialBenchCommon:
    #   spatialbench_scene_indices/waymo_scenes.json
