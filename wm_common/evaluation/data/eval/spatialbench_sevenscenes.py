"""7-Scenes Dense reader. SpatialBench I/O registers depth before resizing."""

from wm_common.evaluation.data.eval.spatialbench_common import SpatialBenchCommon


class SpatialBenchSevenScenes(SpatialBenchCommon):
    SOURCE_DATASET = "7scenes"
    Z_FAR = 10.0  # matches SB SevenScenesReader.DEFAULT_Z_FAR
    DATASET_LABEL = "7scenes"
