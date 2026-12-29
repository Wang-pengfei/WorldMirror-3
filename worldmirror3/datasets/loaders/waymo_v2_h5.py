from wm_common.data.storage.frames import DRIVING_DEPTH
from ._base.driving_h5 import DrivingH5


class WaymoV2_H5_Multi(DrivingH5):
    DATASET_NAME = "WaymoV2"
    DEFAULT_SPLIT_DIRS = ["training", "validation"]
    _DEFAULT_MAX_INTERVAL = 10
    SKIP_KEY = "waymo"
    EDGE_RTOL, FAR_CLAMP_M = DRIVING_DEPTH["waymo_v2"]
