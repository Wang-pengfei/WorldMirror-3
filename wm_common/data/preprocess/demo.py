"""Download only the two public training examples listed in demo.sha256."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
from urllib.request import urlopen

MANIFEST = Path(__file__).parents[2] / "configs/data/demo.sha256"
BEHAVIOR = (
    "https://huggingface.co/datasets/behavior-1k/2025-challenge-demos/"
    "resolve/33639692425296185f245aaa648530178c7b3d2b/"
)
A2D2 = "https://audi-autonomous-driving-dataset.s3.eu-central-1.amazonaws.com/"
DRIVE = "camera_lidar/20180810_150607"
EPISODE = "data/task-0040/episode_00401400.parquet"


def fetch(root, name, digest):
    base = BEHAVIOR if name.startswith(("videos/", "data/")) else A2D2
    path = root / DRIVE / name if name == "cams_lidars.json" else root / name
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with urlopen(base + name, timeout=60) as response:
                data = response.read(32 * 1024**2)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Checksum mismatch for {name}")
            with TemporaryDirectory(dir=path.parent) as tmp:
                verified = Path(tmp) / path.name
                verified.write_bytes(data)
                verified.replace(path)
            return
        except (OSError, ValueError, HTTPException) as exc:
            if attempt == 2:
                raise RuntimeError(f"Could not download {name}. Retry to reuse verified files.") from exc
            sleep(2**attempt)


def download(root):
    import importlib.util

    if any(importlib.util.find_spec(name) is None for name in ("av", "pyarrow")):
        raise ImportError("Install the demo readers with pip install -e '.[train]'")
    print(f"Fetching BEHAVIOR-1K and A2D2 samples into {root} (about 335 MB)", flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = []
        for line in MANIFEST.read_text().splitlines():
            digest, name = line.split()
            jobs.append(pool.submit(fetch, root, name, digest))
        for job in jobs:
            job.result()
    return {
        "behavior1k": [{"path": str(root / EPISODE), "limit": 72}],
        "a2d2": [{"path": str(root / DRIVE), "limit": 72, "estimate_poses": True}],
    }
