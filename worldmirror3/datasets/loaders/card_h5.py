from wm_common.data.storage.frames import DRIVING_DEPTH
from ._base.driving_h5 import DrivingH5


class CARD_H5_Multi(DrivingH5):
    DATASET_NAME = "CARD"
    DEFAULT_SPLIT_DIRS = [None]
    _DEFAULT_MAX_INTERVAL = 2
    SKIP_KEY = "card"
    EDGE_RTOL, FAR_CLAMP_M = DRIVING_DEPTH["card"]
