from wm_common.data.storage.frames import DRIVING_DEPTH
from ._base.driving_h5 import DrivingH5


class A2D2_H5_Multi(DrivingH5):
    DATASET_NAME = "A2D2"
    DEFAULT_SPLIT_DIRS = [None]
    _DEFAULT_MAX_INTERVAL = 20
    SKIP_KEY = "a2d2"
    EDGE_RTOL, FAR_CLAMP_M = DRIVING_DEPTH["a2d2"]
