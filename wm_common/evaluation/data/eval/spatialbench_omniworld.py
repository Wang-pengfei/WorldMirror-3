"""SpatialBench OmniWorld-Game eval loader for dataset_viz.

OmniWorld-Game is a simulated game-engine dataset. SB `OmniworldReader`
inherits BaseReader with `_resolution_override = {"width": 518, "align": 14}`
and `DEFAULT_Z_FAR = 50.0` (larger than the common default).

Depth is stored in the `uint16_png_inverse_encoded` format and is handled by
`_decode_depth` in spatialbench_dtu.py (already supported). Poses are already
metric (metric_scale already multiplied into c2w translations by SB's
preprocessing step), so we do NOT multiply again.
"""

from wm_common.evaluation.data.eval.spatialbench_common import SpatialBenchCommon


class SpatialBenchOmniworld(SpatialBenchCommon):
    SOURCE_DATASET = "omniworld"
    Z_FAR = 50.0  # matches SB OmniworldReader.DEFAULT_Z_FAR
    DATASET_LABEL = "omniworld"
    # Scene index auto-resolved via SpatialBenchCommon:
    #   spatialbench_scene_indices/omniworld_scenes.json

    # Match SB OmniworldReader._resolution_override: width=518, aspect-preserving
    # height aligned to the ViT patch size (14). SB scenes span multiple source
    # resolutions, so a single fixed (W, H) would either up- or down-sample
    # unevenly. `SpatialBenchCommon._resolve_resolution` reproduces SB
    # `_compute_resolution`'s dict branch when this is non-None.
    RESOLUTION_OVERRIDE = {"width": 518, "align": 14}
