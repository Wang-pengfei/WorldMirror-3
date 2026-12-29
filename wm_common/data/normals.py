"""Shared H5 camera-normal decoding for both training pipelines."""
import numpy as np


def decode_normal(raw, depth=None, *, normalize_float=False, min_length=0.2):
    """Decode once to float32. Apply depth masking only when requested by the source."""
    raw = np.asarray(raw)
    normal = raw.astype(np.float32)
    if raw.dtype == np.uint8:
        normal = normal / 255.0 * 2.0 - 1.0
    if raw.dtype == np.uint8 or normalize_float:
        length = np.linalg.norm(normal, axis=-1, keepdims=True)
        # Most sources encode invalid normals as (128,128,128). Cubemaps use depth validity.
        valid = length > min_length
        normal = np.divide(normal, length, out=np.zeros_like(normal), where=valid)
    if depth is not None:
        normal[depth <= 0] = 0
    return normal
