"""Decode ordered inputs, run the release pipeline and pack the Three.js scene."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import re
from time import monotonic
import os

import numpy as np
from PIL import Image, ImageOps
import torch

from torchvision.transforms.functional import to_tensor

from delta3r.pipeline import _frame_results
from delta3r.video import DEFAULT_FPS, MAX_PIXELS, sample_video
from wm_common.align.chunker import OVERLAP, WINDOW_SIZE, plan_chunks
from wm_common.demo import DEFAULT_LONG_EDGE
from wm_common.demo.download import save_cloud
from wm_common.demo.filters import estimate_sky
from wm_common.demo.scene import BLOCK, InputError, preview_rows

HOSTED = os.environ.get("DELTA3R_HOSTED") == "1"
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def frames(paths, sample_fps, limit=None):
    """Sample the nearest video frames without duplicating low-rate inputs."""
    if paths[0].suffix in IMAGE_TYPES:
        if HOSTED and len(paths) > 64:
            raise InputError("Upload up to 64 images.")
        paths = paths[:limit]
        for i, path in enumerate(paths):
            try:
                with Image.open(path, formats=("JPEG", "PNG", "WEBP", "TIFF", "BMP")) as source:
                    if source.width * source.height > MAX_PIXELS:
                        raise InputError("Images must be at most 16 megapixels.")
                    image = ImageOps.exif_transpose(source).convert("RGB")
            except (OSError, Image.DecompressionBombError) as exc:
                raise InputError(f"Cannot read image {i+1}.") from exc
            yield image, i/DEFAULT_FPS, len(paths)
        return
    try:
        yield from sample_video(paths[0], sample_fps, limit, hosted=HOSTED)
    except ValueError as exc:
        raise InputError(str(exc)) from exc


def resize_frame(image, long_edge=DEFAULT_LONG_EDGE):
    """Keep the long edge fixed and align the short edge to the model patch size."""
    scale = long_edge / max(image.size)
    size = tuple(max(16, round(side * scale / 16) * 16) for side in image.size)
    return to_tensor(image.resize(size, Image.Resampling.LANCZOS))


def lookahead(source, thread_name):
    """Pull one item ahead and join the worker before the source is closed."""
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix=thread_name) as pool:
        pending = pool.submit(next, source, None)
        while (item := pending.result()) is not None:
            pending = pool.submit(next, source, None)
            yield item


def decoded(paths, sample_fps, long_edge=DEFAULT_LONG_EDGE, limit=None):
    # Decode the next frame during Lanczos resizing. Limit full-resolution
    # buffering to one extra frame, independent of the input length.
    shape = None
    elapsed = 0
    source = frames(paths, sample_fps, limit)
    images = lookahead(source, "video")
    try:
        start = monotonic()
        for image, timestamp, n in images:
            frame = resize_frame(image, long_edge)
            if shape and frame.shape != shape:
                raise InputError("Use images with a consistent aspect ratio.")
            shape = frame.shape
            elapsed += monotonic() - start
            yield frame, timestamp, n, elapsed
            start = monotonic()
    finally:
        images.close()
        source.close()


def kv_rows(pipe, inputs, progress):
    session = None
    pending = deque()
    recent = deque(maxlen=25)
    predicted = 0
    compute = 0
    start = monotonic()
    try:
        for i, (image, timestamp, n, elapsed) in enumerate(inputs, 1):
            if session is None:
                session = pipe.stream(width=image.shape[-1])
            pending.append((image, timestamp))
            progress(f"Reconstructing · {i} / {n}", stage="inference", total=n,
                     decoded=i, decode_s=elapsed)
            tick = monotonic()
            rows = list(session.push(image))
            if i == n:
                rows.extend(session.flush())
            now = monotonic()
            compute += now - tick
            if not rows:
                continue
            info = {}
            if not predicted:
                info["first_prediction_s"] = now - start
            predicted += len(rows)
            if predicted >= BLOCK:
                recent.append((predicted, now))
            if len(recent) > 1:
                fps = (predicted - recent[0][0]) / max(now - recent[0][1], 1e-6)
                info.update(fps=fps, eta_s=(n - predicted) / fps)
            progress(f"Reconstructing · {predicted} / {n}", done=predicted,
                     inference_s=compute, **info)
            for row in rows:
                yield (*pending.popleft(), row, n)
        if pending:
            raise ValueError("Missing stream predictions")
    finally:
        if session is not None and hasattr(session, "reset"):
            session.reset()


def window_scene(pipe, inputs, progress, folder, sky, fps):
    frames_in, times = [], []
    for image, timestamp, n, elapsed in inputs:
        frames_in.append(image)
        times.append(timestamp)
        progress(f"Decoding · {len(times)} / {n}", stage="decode", total=n,
                 decoded=len(times), decode_s=elapsed)
    images = torch.stack(frames_in)
    del frames_in
    specs = plan_chunks(n, WINDOW_SIZE, OVERLAP)

    def report(message):
        chunk = re.match(r"\[chunk (\d+)\] (.*)", message)
        if chunk:
            index = int(chunk[1])
            info = {"done": specs[index].end} if chunk[2].startswith("done") else {}
            progress(f"Window {index+1} / {len(specs)}", stage="windows", **info)
        else:
            stage = {"Aligning windows": "align", "Searching for loops": "retrieve",
                     "Finalizing camera trajectory": "optimize"}.get(message, "verify")
            progress(message, stage=stage)

    batch = pipe(images, mode="vo", window_size=WINDOW_SIZE, overlap=OVERLAP,
                 progress=report)
    rows = ((image, timestamp, row, n) for image, timestamp, row in
            zip(images, times, _frame_results(batch), strict=True))
    pack(folder, rows, progress, None, sky, "vo", fps)


def pack(folder, rows, progress, stream, sky, mode="kv", fps=DEFAULT_FPS):
    # The shared exporter consumes the stream once. Keep the original timestamps,
    # including those of low-rate videos sampled below the requested FPS.
    from itertools import chain
    from wm_common.utils.export import export_sequence

    rows = iter(rows)
    first = next(rows, None)
    if first is None:
        raise InputError("No frames decoded.")
    n = first[3]
    times = np.zeros(n, dtype=np.float64)

    def timed_rows():
        for i, row in enumerate(chain((first,), rows)):
            times[i] = row[1]
            yield row

    export_sequence(folder / "results", [f"{i:06d}" for i in range(n)],
                    preview_rows(folder, timed_rows(), progress, stream, sky),
                    {"model": "delta3r"}, mode=mode, fps=fps, timestamps=times,
                    formats=("frames", "svg"))
    save_cloud(folder, folder / "results")


def reconstruct(pipe, paths, mode, sample_fps, folder, progress, *, stream=None, sky=estimate_sky,
                long_edge=DEFAULT_LONG_EDGE, limit=None):
    progress("Reading input", stage="decode")
    fps = DEFAULT_FPS if paths[0].suffix in IMAGE_TYPES else sample_fps
    inputs = decoded(paths, sample_fps, long_edge, limit)
    try:
        if mode == "vo":
            window_scene(pipe, inputs, progress, folder, sky, fps)
            return
        if stream is not None:
            stream.mkdir(exist_ok=True, parents=True)
        prepared = lookahead(inputs, "resize")
        rows = kv_rows(pipe, prepared, progress)
        try:
            pack(folder, rows, progress, stream, sky, fps=fps)
        finally:
            rows.close()
            prepared.close()
    finally:
        inputs.close()
