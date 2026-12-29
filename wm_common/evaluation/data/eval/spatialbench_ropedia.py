"""SpatialBench Ropedia eval loader for dataset_viz.

Ropedia is an outdoor "rope-scan" dataset. SB `RopediaReader` differs from
BaseReader in two ways:

* ``conf_threshold=0.5`` (not the BaseReader default of 0.3) is applied to
  the per-frame conf_masks. `_read_frame_sb` already honours our
  ``CONF_THRESHOLD`` class attribute, so we just set it here.

* An 80th-percentile far-side depth outlier filter runs in `_postprocess`.
  The high-proportion far-end pixels are almost always Gaussian-splat
  noise from the reconstruction pipeline, so SB zeros them out. We plug
  the same call into `SpatialBenchCommon._postprocess_depth` (a no-op
  default hook that no other migrated loader touches).
"""

import numpy as np

from wm_common.evaluation.data.eval.spatialbench_common import SpatialBenchCommon


def _threshold_depth_max_percentile(
    depth: np.ndarray, max_percentile: float = 80.0
) -> np.ndarray:
    """Inlined equivalent of `benchmark.utils.misc.threshold_depth_map`
    restricted to the "max_percentile only" branch that Ropedia uses (SB
    calls it with min_percentile=-1). Kept local so dataset_viz doesn't
    need SpatialBench on PYTHONPATH.
    """
    if depth is None or max_percentile <= 0:
        return depth
    thr = np.nanpercentile(depth, max_percentile)
    if thr is not None and thr > 0:
        depth[depth > thr] = 0.0
    return depth


class SpatialBenchRopedia(SpatialBenchCommon):
    SOURCE_DATASET = "ropedia"
    Z_FAR = 8.0  # matches SB RopediaReader.DEFAULT_Z_FAR
    DATASET_LABEL = "ropedia"
    # Scene index auto-resolved via SpatialBenchCommon:
    #   spatialbench_scene_indices/ropedia_scenes.json

    # SB RopediaReader.__init__(conf_threshold=0.5) -- override the common
    # default (0.3). `_read_frame_sb` reads this off the class attr.
    CONF_THRESHOLD = 0.5

    def _postprocess_depth(self, depth, meta, frame_idx):
        # Match SB `RopediaReader._postprocess`:
        #     threshold_depth_map(depth, max_percentile=80, min_percentile=-1)
        return _threshold_depth_max_percentile(depth, max_percentile=80.0)
