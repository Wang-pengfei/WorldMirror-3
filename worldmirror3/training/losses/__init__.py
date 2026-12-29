"""Supervised loss functions for WorldMirror 3."""
from .camera import CameraLoss
from .depth import DepthLoss
from .supervised import SupervisedLoss
from .utils import Depth2Normal

__all__ = ["CameraLoss", "DepthLoss", "Depth2Normal", "SupervisedLoss"]
