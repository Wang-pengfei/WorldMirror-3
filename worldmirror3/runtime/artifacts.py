"""Helpers for writing run artifacts and releasing per-request model state."""
import json
from pathlib import Path
import os


def write_json(path, data):
    """Atomically write ``data`` as indented JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    tmp_path.replace(path)


def to_cpu_float(value):
    """Recursively move tensors to CPU and cast floating-point tensors to float32."""
    import torch
    if isinstance(value, torch.Tensor):
        result = value.detach().cpu()
        return result.float() if result.is_floating_point() else result
    if isinstance(value, dict):
        return {k: to_cpu_float(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_cpu_float(v) for v in value]
    if isinstance(value, tuple):
        return tuple(to_cpu_float(v) for v in value)
    return value


def clear_request_state(model):
    """Release per-request references after success, a failed forward pass or cleanup."""
    if hasattr(model, '_current_views'):
        model._current_views = None
    for name in ('_serial_aux_depth_cache', '_serial_aux_camera_cache'):
        cache = getattr(model, name, None)
        if cache is not None:
            cache.clear()
    transformer = getattr(model, 'visual_geometry_transformer', None)
    if transformer is not None and hasattr(transformer, '_extra_cam_tokens'):
        transformer._extra_cam_tokens = None
