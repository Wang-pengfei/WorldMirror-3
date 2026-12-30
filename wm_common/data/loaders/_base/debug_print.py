"""Opt-in dataset diagnostics and timing output."""
from __future__ import annotations

import os


_TRUTHY = {"1", "true", "yes", "on"}


def _env_flag(name: str, default: str = "0") -> bool:
    """Return ``True`` iff the env var is set to a truthy value."""
    return os.environ.get(name, default).strip().lower() in _TRUTHY


# Resolved once at import time; flipping the env after import has no effect.
DEBUG_TIMING: bool = _env_flag("WORLDMIRROR3_DEBUG_TIMING")
DEBUG_VERBOSE: bool = _env_flag("WORLDMIRROR3_DEBUG_VERBOSE")


def debug_timing(*args, **kwargs) -> None:
    """Print timing details if enabled."""
    if DEBUG_TIMING:
        print(*args, **kwargs)


def debug_verbose(*args, **kwargs) -> None:
    """Print verbose diagnostics if enabled."""
    if DEBUG_VERBOSE:
        print(*args, **kwargs)


__all__ = [
    "DEBUG_TIMING",
    "DEBUG_VERBOSE",
    "debug_timing",
    "debug_verbose",
]
