from wm_common.data.storage.frames import DRIVING_DEPTH
from ._base.driving_h5 import DrivingH5


class DDAD_H5_Multi(DrivingH5):
    DATASET_NAME = "DDAD"
    DEFAULT_SPLIT_DIRS = ["train", "val"]
    _DEFAULT_MAX_INTERVAL = 15
    SKIP_KEY = "ddad"
    EDGE_RTOL, FAR_CLAMP_M = DRIVING_DEPTH["ddad"]
