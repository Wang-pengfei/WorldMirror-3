"""Shared browser reconstruction studio."""

DEFAULT_LONG_EDGE = 512
LONG_EDGES = (384, 512, 640, 768)


def resolution(form):
    size = int(form.get("resolution", DEFAULT_LONG_EDGE))
    if size not in LONG_EDGES:
        raise ValueError("Unsupported long edge")
    return size
