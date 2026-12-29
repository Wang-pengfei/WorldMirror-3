"""WildRGBD shares CO3D object sampling, with metric depth and five-digit frame names."""
from .co3d_h5 import Co3d_H5_Multi


class WildRGBD_H5_Multi(Co3d_H5_Multi):
    cache_name = "wildrgbd"
    dataset_label = "WildRGBD"
    is_metric = True
    excluded = (("box", "scenes/scene_257"),)
    image_pattern = "rgb/{:05d}.jpg"
