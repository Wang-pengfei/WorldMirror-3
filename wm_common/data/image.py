from wm_common.utils.image import imread_cv2 as imread_cv2
from typing import Optional, Dict
import torchvision.transforms as tvf

ToTensor = tvf.Compose([tvf.ToTensor()])


def ImageAugmentation(
    apply_aug: bool = False,
    color_jitter: Optional[Dict[str, float]] = None,
    gray_scale: bool = True,
    gau_blur: bool = False
) -> tvf.Compose:
    """Create a composition of image augmentations.

    Args:
        color_jitter: Dictionary containing color jitter parameters:
            - brightness: float (default: 0.5)
            - contrast: float (default: 0.5)
            - saturation: float (default: 0.5)
            - hue: float (default: 0.1)
            - p: probability of applying (default: 0.9)
            If None, uses default values
        gray_scale: Whether to apply random grayscale (default: True)
        gau_blur: Whether to apply gaussian blur (default: False)

    Returns:
        A Compose object, empty when augmentation is disabled.
    """
    if not apply_aug:
        # An empty Compose is an identity and is picklable by spawn workers.
        return tvf.Compose([])

    transform_list = []
    default_jitter = {
        "brightness": 0.5,
        "contrast": 0.5,
        "saturation": 0.5,
        "hue": 0.1,
        "p": 0.9
    }

    # Handle color jitter
    if color_jitter is not None:
        # Merge with defaults for missing keys
        effective_jitter = {**default_jitter, **color_jitter}
    else:
        effective_jitter = default_jitter

    transform_list.append(
        tvf.RandomApply(
            [
                tvf.ColorJitter(
                    brightness=effective_jitter["brightness"],
                    contrast=effective_jitter["contrast"],
                    saturation=effective_jitter["saturation"],
                    hue=effective_jitter["hue"],
                )
            ],
            p=effective_jitter["p"],
        )
    )

    if gray_scale:
        transform_list.append(tvf.RandomGrayscale(p=0.05))

    if gau_blur:
        transform_list.append(
            tvf.RandomApply(
                [tvf.GaussianBlur(5, sigma=(0.1, 1.0))], p=0.05
            )
        )

    return tvf.Compose(transform_list)
