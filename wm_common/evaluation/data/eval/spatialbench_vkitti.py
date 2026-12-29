"""SpatialBench VKITTI eval loader for dataset_viz.

Virtual KITTI (synthetic driving). SB reader `VkittiReader` inherits
BaseReader with no overrides.
"""

from wm_common.evaluation.data.eval.spatialbench_common import SpatialBenchCommon


class SpatialBenchVKITTI(SpatialBenchCommon):
    SOURCE_DATASET = "vkitti"
    Z_FAR = 80.0  # matches SB VkittiReader.DEFAULT_Z_FAR
    DATASET_LABEL = "vkitti"
    # Scene index auto-resolved via SpatialBenchCommon:
    #   spatialbench_scene_indices/vkitti_scenes.json
