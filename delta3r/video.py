"""Uniform video sampling shared by the Delta3R CLI and web demo."""
import math

import cv2
from PIL import Image

MAX_PIXELS = 16_777_216
DEFAULT_FPS = 8
VIDEO_TYPES = {".mp4", ".mov", ".webm", ".gif", ".avi"}


def sample_video(path, sample_fps, limit=None, *, hosted=False):
    """Yield RGB frames, source timestamps and total sample count in order."""
    if not math.isfinite(sample_fps) or sample_fps <= 0:
        raise ValueError("Sample rate must be positive and finite.")
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        pixels = cap.get(cv2.CAP_PROP_FRAME_WIDTH) * cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if not cap.isOpened() or not 0 < fps <= 240 or n < 1 or pixels > MAX_PIXELS:
            raise ValueError("Cannot read this video. Try an H.264 MP4 up to 4K.")
        rate = min(fps, sample_fps)
        # Target i rounds to a valid source frame iff i * fps / rate < n - 0.5.
        total = math.ceil((n - .5) * rate / fps)
        if limit is not None:
            total = min(total, limit)
        if hosted and (total > 64 or n / fps > 30):
            raise ValueError("Use up to 30 seconds and 64 sampled frames. Lower the sampling rate or trim the video.")
        src = 0
        for i in range(total):
            target = math.floor(i * fps / rate + .5)
            while src <= target:
                if not cap.grab():
                    raise ValueError("Video ended unexpectedly.")
                src += 1
            ok, bgr = cap.retrieve()
            if not ok:
                raise ValueError("Cannot decode a video frame.")
            yield Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), target/fps, total
    finally:
        cap.release()
