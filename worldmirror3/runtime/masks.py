"""ONNX sky segmentation and depth-edge filtering."""
from wm_common.utils.depth import depth_edge
from wm_common.utils.sky import get_sky_session as _get_sky_session, sky_provider
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import cv2
import numpy as np
from worldmirror3.runtime.images import load_rgb_image


def compute_sky_mask(img_paths, H, W, S, model_path, device):
    """Compute sky segmentation mask [S, H, W] (True=non-sky, False=sky)."""
    provider = sky_provider(device)
    model_path = str(Path(model_path).expanduser().absolute())
    device_id = device.index or 0
    session = _get_sky_session(model_path, provider, device_id)
    sky_mask = np.empty((S, H, W), dtype=bool)

    def _preprocess(path):
        with load_rgb_image(path) as image:
            original_size = image.size
            rgb = cv2.resize(np.asarray(image), (320, 320)).astype(np.float32)
        normalized = (rgb / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        tensor = normalized.transpose(2, 0, 1)[None].astype(np.float32)
        return tensor, original_size
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    workers = max(1, int(os.environ.get('SKYSEG_IO_WORKERS', '4')))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        paths = iter(img_paths)
        pending = deque((pool.submit(_preprocess, p) for _, p in zip(range(workers * 2), paths)))
        index = 0
        while pending:
            tensor, original_size = pending.popleft().result()
            try:
                output = session.run([output_name], {input_name: tensor})[0]
            except Exception:
                if provider != 'auto' or 'CUDAExecutionProvider' not in session.get_providers():
                    raise
                print('[SkySeg] CUDA execution failed; retrying on CPU.')
                session = _get_sky_session(model_path, 'cpu', device_id)
                output = session.run([output_name], {input_name: tensor})[0]
            output = np.asarray(output).squeeze()
            lo, hi = (output.min(), output.max())
            normalized = (output - lo) / max(float(hi - lo), np.finfo(np.float32).eps)
            small = (normalized * 255).astype(np.uint8)
            resized = cv2.resize(small, original_size)
            non_sky = np.where(resized < 32, 255, 0).astype(np.uint8)
            sky_mask[index] = cv2.resize(non_sky, (W, H)) > 0
            index += 1
            next_path = next(paths, None)
            if next_path is not None:
                pending.append(pool.submit(_preprocess, next_path))
    print(f'[Mask] ONNX sky mask computed for {S} frames')
    return sky_mask


def compute_filter_mask(depth, sky_mask, edge_depth_threshold):
    """Keep valid depth outside the sky and away from depth discontinuities."""
    depth = np.asarray(depth)
    keep = np.empty(depth.shape, dtype=bool)
    for index, values in enumerate(depth):
        valid = np.isfinite(values) & (values > 0)
        edge = depth_edge(values, edge_depth_threshold,
                          valid) if edge_depth_threshold > 0 else np.zeros(values.shape, bool)
        keep[index] = valid & ~edge
        if sky_mask is not None:
            keep[index] &= sky_mask[index]
    return keep
