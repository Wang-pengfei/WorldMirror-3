from wm_common.data.storage.frames import DRIVING_DEPTH
from ._base.driving_h5 import DrivingH5


class PandaSet_H5_Multi(DrivingH5):
    DATASET_NAME = "PandaSet"
    DEFAULT_SPLIT_DIRS = ["train"]
    _DEFAULT_MAX_INTERVAL = 15
    SKIP_KEY = "pandaset"
    EDGE_RTOL, FAR_CLAMP_M = DRIVING_DEPTH["pandaset"]
