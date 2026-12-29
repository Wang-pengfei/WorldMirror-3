from wm_common.data.storage.frames import DRIVING_DEPTH
from ._base.driving_h5 import DrivingH5


class DSEC_H5_Multi(DrivingH5):
    DATASET_NAME = "DSEC"
    DEFAULT_SPLIT_DIRS = ["train"]
    _DEFAULT_MAX_INTERVAL = 5
    SKIP_KEY = "dsec"
    EDGE_RTOL, FAR_CLAMP_M = DRIVING_DEPTH["dsec"]
