"""Shared evaluation checks and compatibility for saved Dense metadata."""


def check_open3d():
    """Probe in isolation so Open3D stays out of the GPU inference process."""
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-c", "import open3d"], capture_output=True, text=True
    )
    if result.returncode:
        detail = result.stderr.strip().splitlines()
        reason = detail[-1] if detail else f"exit {result.returncode}"
        raise RuntimeError(
            f"Point cloud evaluation requires Open3D ({reason}). "
            'Install the eval extra with pip install -e ".[eval]". '
            "For missing libGL.so.1 install libgl1 or see docs/en/installation.md."
        )


def canonical_mode(name):
    """Normalize the original VO spelling in saved runs only."""
    return "vo" if name == "window_loop" else name


def canonical_recipe(name):
    return {"balance_kv": "kv", "balance_window_loop": "vo", "v0_window_loop": "v0_vo"}.get(name, canonical_mode(name))


def recipe_argument(name):
    """Keep the legacy KV alias separate from saved VO metadata."""
    return "kv" if name == "balance_kv" else name
