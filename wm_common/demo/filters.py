"""Per-point exclusion flags for the web viewer and its PLY download."""
import logging
from pathlib import Path

import cv2
import numpy as np

from wm_common.utils.sky import get_sky_session, sky_provider

SKY = 1
EDGE = 2


def estimate_sky(rgb, depth):
    """Offline fallback: distant sky-colored regions connected to the top."""
    r, g, b = cv2.split(rgb.astype(np.int16))
    blue = (b > r + 15) & (b >= g) & (g >= r) & (b > 110)
    pale = (r > 165) & (g > 165) & (b > 165) & (np.abs(b - r) < 38)
    far = depth > 3 * np.median(depth[::4, ::4])
    _, labels = cv2.connectedComponents(((blue | pale) & far).astype("u1"))
    top = np.unique(labels[0])
    return np.isin(labels, top[top > 0])


class SkySeg:
    """One SkySeg session per serial reconstruction worker."""

    def __init__(self, path, device=None):
        if device is None:
            import torch
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.path = str(Path(path).resolve())
        self.provider = sky_provider(device)
        self.device_id = device.index or 0
        try:
            self.session = get_sky_session(self.path, self.provider, self.device_id, algorithm="HEURISTIC")
        except ImportError:
            if self.provider == "cuda":
                raise
            logging.getLogger("uvicorn.error").warning("SkySeg using OpenCV on CPU")
            self.session = None
            self.net = cv2.dnn.readNetFromONNX(self.path)

    @property
    def backend(self):
        return self.session.get_providers()[0] if self.session else "OpenCV CPU"

    def __call__(self, rgb, depth):
        image = cv2.resize(rgb, (320, 320)).astype(np.float32) / 255
        image -= (.485, .456, .406)
        image /= (.229, .224, .225)
        tensor = np.ascontiguousarray(image.transpose(2, 0, 1)[None])
        if self.session is not None:
            name = self.session.get_inputs()[0].name
            try:
                scores = self.session.run(None, {name: tensor})[0]
            except Exception:
                if self.provider != "auto" or self.backend != "CUDAExecutionProvider":
                    raise
                logging.getLogger("uvicorn.error").warning("SkySeg CUDA failed, retrying on CPU")
                self.session = get_sky_session(self.path, "cpu", self.device_id)
                scores = self.session.run(None, {name: tensor})[0]
        else:
            self.net.setInput(tensor)
            scores = self.net.forward()
        # Scores are probabilities. Normalizing each frame would create sky indoors.
        return cv2.resize(scores.squeeze(), depth.shape[::-1]) >= .5


def point_flags(rgb, depth, sky, *, levels=False):
    """Keep the two legacy flags and encode depth jumps in half-percent steps."""
    valid = depth > 0
    high = cv2.dilate(np.where(valid, depth, -np.inf), None)
    low = cv2.erode(np.where(valid, depth, np.inf), None)
    ratio = np.divide(high - low, depth, out=np.zeros_like(depth), where=valid)
    flags = (ratio > .03).astype("u1") * EDGE
    if sky is not None:
        flags |= sky(rgb, depth).astype("u1") * SKY
    if levels:
        flags |= np.ceil(np.clip(ratio * 200, 0, 31)).astype("u1") << 2
    return flags
