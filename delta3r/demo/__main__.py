"""Delta3R streaming and windowed reconstruction."""
import argparse
from functools import lru_cache
import hashlib
from contextlib import closing
from itertools import islice
from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import FileResponse
import torch
import uvicorn

from delta3r.pipeline import Delta3RPipeline, sha256
from wm_common.demo import resolution
from wm_common.demo.server import studio
from wm_common.demo.scene import InputError
from wm_common.demo.filters import SkySeg, estimate_sky
from delta3r.video import VIDEO_TYPES
from .preview import DEMO, ROOT, examples_in
from .reconstruction import HOSTED, DEFAULT_FPS, IMAGE_TYPES, WINDOW_SIZE, OVERLAP, frames, reconstruct

DEFAULT_CACHE = ROOT / "outputs/demo-cache"


@lru_cache(maxsize=16)
def example_digest(path, identity):
    return sha256(path)


class DeltaDemo:
    name = "delta3r"
    hosted = HOSTED
    upload_mib = 64 if HOSTED else 512
    max_files = 64 if HOSTED else float("inf")
    file_limit = upload_mib * 1024**2
    image_types = IMAGE_TYPES
    video_types = VIDEO_TYPES
    brand = dict(title="Delta3R", subtitle="Streaming 3D Reconstruction", logo="delta3r.svg",
                 project="https://dekuliutesla.github.io/delta3r.github.io/", paper="2612.31363",
                 limits="64 MiB · 64 frames · 30 s max" if HOSTED else "Up to 512 MiB")

    def __init__(self, checkpoint, factory, cache, sky_model, examples_dir):
        self.checkpoint, self.factory, self.cache = checkpoint, factory, Path(cache)
        self.examples = examples_in(Path(examples_dir))
        self.previews = Path(examples_dir) / "previews"
        self.sky_model = Path(sky_model)
        self.sky = self.sky_key = None

    def load(self):
        return self.factory(self.checkpoint)

    def gallery(self):
        return None

    def example_paths(self, key, options):
        return [self.examples[key]]

    def preview(self, name):
        if name in {p.name for p in self.examples.values()} or (name.endswith(".jpg") and name[:-4] in self.examples):
            return FileResponse(self.previews / name, headers={"Cache-Control": "public, max-age=86400"})
        raise HTTPException(404)

    @staticmethod
    def sample_video(paths, fps, limit):
        if not 1 <= fps <= 30 or (limit < 1 or HOSTED and limit > 64):
            raise InputError("Check the sampling settings.")
        images = []
        with closing(frames(paths, fps, limit)) as source:
            for image, _, _ in islice(source, 12):
                image.thumbnail((192, 108))
                images.append(image)
        return images

    def options(self, form):
        mode = form.get("mode", "kv")
        fps = float(form.get("sample_fps", DEFAULT_FPS))
        if mode not in ("kv", "vo") or not 1 <= fps <= 30:
            raise ValueError
        limit = int(form["max_frames"]) if form.get("max_frames") else None
        if limit is not None and (limit < 1 or HOSTED and limit > 64):
            raise ValueError
        return mode, fps, resolution(form), limit, form.get("remove_sky", "true") == "true"

    def cache_path(self, pipe, paths, options):
        if self.sky_key is None:
            self.sky_key = sha256(self.sky_model) if self.sky_model.is_file() else "estimate"
        mode, fps, size, limit, use_sky = options
        variant = (WINDOW_SIZE, OVERLAP) if mode == "vo" else "stream"
        stat = paths[0].stat()
        digest = example_digest(paths[0], (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
        key = f"v9-{use_sky}-{limit}-{self.sky_key}-{variant}-{pipe.metadata['checkpoint_sha256']}-{digest}-{mode}-{size}-{fps}"
        return self.cache / hashlib.sha256(key.encode()).hexdigest()

    def segmenter(self, pipe):
        if self.sky is None:
            self.sky = SkySeg(self.sky_model, getattr(pipe, "device", None)) if self.sky_model.is_file() else estimate_sky
        return self.sky

    def predict(self, pipe, paths, options, work, job):
        mode, fps, size, limit, use_sky = options
        sky = self.segmenter(pipe) if use_sky else None
        reconstruct(pipe, paths, mode, fps, work, job.progress, sky=sky, long_edge=size, limit=limit,
                    stream=job.root / "stream" if mode == "kv" else None)
        job.info["sky_backend"] = getattr(sky, "backend", "estimate") if use_sky else "off"


def create_app(checkpoint=None, cache=DEFAULT_CACHE, factory=Delta3RPipeline,
               sky_model=ROOT / "checkpoints/skyseg.onnx", *, preload=False, examples_dir=DEMO):
    return studio(DeltaDemo(checkpoint, factory, cache, sky_model, examples_dir), preload=preload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE, help="Cache for built-in example results")
    parser.add_argument("--examples-dir", type=Path, default=DEMO, help="Example videos and previews/ folder")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8081)
    args = parser.parse_args()
    if args.checkpoint is not None and not args.checkpoint.is_file():
        parser.error(f"Missing checkpoint {args.checkpoint}. See README.md for setup.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    app = create_app(args.checkpoint, cache=args.cache_dir, examples_dir=args.examples_dir, preload=True)
    uvicorn.run(app, host=args.host, port=args.port, access_log=False)


if __name__ == "__main__":
    main()
