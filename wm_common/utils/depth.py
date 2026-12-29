"""Depth discontinuities shared by RGB-D readers and reconstruction filters."""
import cv2
import numpy as np


def depth_edge(depth, rtol, mask=None):
    """Compare a pixel with its 3x3 depth range, optionally ignoring invalid neighbors."""
    depth = np.asarray(depth)
    if depth.ndim != 2:
        raise ValueError("Expected one HxW depth map")
    if depth.dtype not in (np.float32, np.float64):
        depth = depth.astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        if mask is None:
            span = cv2.morphologyEx(depth, cv2.MORPH_GRADIENT, None, borderType=cv2.BORDER_REPLICATE)
        else:
            high = cv2.dilate(np.where(mask, depth, -np.inf), None, borderType=cv2.BORDER_REPLICATE)
            low = cv2.dilate(np.where(mask, -depth, -np.inf), None, borderType=cv2.BORDER_REPLICATE)
            span = high + low
        return span / depth > rtol
