"""Serve WorldMirror 3 with the shared interactive viewer."""
import argparse
import math
from collections import deque
from dataclasses import replace
from pathlib import Path
import re
import tempfile

from fastapi import HTTPException
import torch
import uvicorn

from wm_common.demo import resolution
from wm_common.demo.download import save_cloud
from wm_common.demo.filters import SkySeg, estimate_sky
from wm_common.demo.scene import preview_rows
from wm_common.demo.server import jpeg, studio
from wm_common.results import Reconstruction
from worldmirror3.pipeline import ROOT, WorldMirrorPipeline
from worldmirror3.runtime import weights
from worldmirror3.runtime.config import InferenceConfig, MAX_VIEWS
from worldmirror3.runtime.inputs import IMAGE_SUFFIXES, VIDEO_SUFFIXES
from .inputs import (AERIAL, COVERS, MAX_FILE_BYTES, MAX_TOTAL_BYTES, check_source,
                     example_scenes, preview_video, thumbnail)

DEFAULT_OUTPUT = ROOT / "outputs/gradio"
DEFAULTS = InferenceConfig()


def frames(scene):
    for i in range(len(scene)):
        frame = scene.frame(i)
        image = torch.from_numpy(frame["image"]).permute(2, 0, 1).float() / 255
        row = dict(camera_poses=scene.c2w[i], camera_intrs=scene.intrinsics[i],
                   depth=frame["depth"], depth_conf=frame["conf"])
        yield image, float(scene.timestamps[i]), {k: torch.as_tensor(v) for k, v in row.items()}, len(scene)


class WorldMirrorDemo:
    sample_video = staticmethod(preview_video)
    name = "worldmirror3"
    hosted = False
    max_files = MAX_VIEWS
    upload_mib = MAX_TOTAL_BYTES // 1024**2
    file_limit = MAX_FILE_BYTES
    image_types = IMAGE_SUFFIXES
    video_types = VIDEO_SUFFIXES
    brand = dict(title="WorldMirror 3", subtitle="Multi-view 3D Reconstruction", logo="worldmirror3.svg",
                 project="https://wang-pengfei.github.io/WorldMirror3_page/", paper="2612.30758",
                 limits="Up to 400 views · 256 MiB per file · 512 MiB total")

    def __init__(self, factory, output_dir, examples_dir):
        self.load = factory
        self.output = Path(output_dir).expanduser().resolve()
        scenes = example_scenes(examples_dir)
        self.examples = {f"W{i}": paths for i, paths in enumerate(scenes.values())}
        self.names = dict(zip(self.examples, scenes))

    def gallery(self):
        return [[key, name.replace("_", " "), len(self.examples[key]), name == AERIAL]
                for key, name in self.names.items()]

    def example_paths(self, key, options):
        # Gallery images have no timestamps. One nominal second per image
        # keeps the default sequence intact without repeating frames.
        paths = self.examples[key]
        return [paths[int(i / options.fps)] for i in range(math.ceil(len(paths) * options.fps))]

    def preview(self, name):
        match = re.fullmatch(r"(W[0-9]+)(?:-([0-9]{1,3}))?\.jpg", name)
        if not match or match[1] not in self.examples:
            raise HTTPException(404)
        files = self.examples[match[1]]
        index = int(match[2]) if match[2] else COVERS.get(self.names[match[1]], 0)
        if index >= len(files):
            raise HTTPException(404)
        return jpeg(thumbnail(files[index]))

    def options(self, form):
        size = resolution(form)
        fps = float(form.get("sample_fps", DEFAULTS.fps))
        limit = int(form.get("max_frames", MAX_VIEWS))
        edge = float(form.get("edge_threshold", DEFAULTS.edge_threshold))
        aerial = self.names.get(form.get("example")) == AERIAL
        if (form.get("mode", "multi") != "multi"
                or not .25 <= fps <= 12 or not 1 <= limit <= MAX_VIEWS or not 0 <= edge <= .15):
            raise ValueError
        if form.get("example"):
            fps = min(fps, 1.0)
        return InferenceConfig(target_size=size, fps=fps, max_frames=limit, edge_threshold=edge,
                               sky_filter=form.get("remove_sky", str(not aerial).lower()) == "true",
                               visibility_filter=form.get("visibility", "true") == "true", align=not aerial)

    def cache_path(self, pipe, paths, options):
        return None

    def segmenter(self, pipe):
        if not isinstance(pipe, WorldMirrorPipeline):
            return estimate_sky
        pipe.sky_model = weights.resolve_sky_model(pipe.sky_model)
        return SkySeg(pipe.sky_model, pipe.device)

    def predict(self, pipe, paths, config, work, job):
        job.progress("Reconstructing views", stage="inference")
        source = check_source(paths)
        self.output.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.output) as tmp:
            output = Path(tmp) / "results"
            # Preserve source pixels and frame order for reversible filters.
            # The CLI keeps its own voxel fusion and visibility settings.
            raw_config = replace(config, export_format=("frames", "svg"), sky_filter=False,
                                 edge_threshold=0, visibility_filter=False, voxel_size=0)
            pipe(source, output, config=raw_config)
            scene = Reconstruction(output)
            sky = self.segmenter(pipe) if config.sky_filter else None
            job.progress("Preparing point cloud", stage="pack", total=len(scene))
            deque(preview_rows(work, frames(scene), job.progress, None, sky), maxlen=0)
            job.info["sky_backend"] = getattr(sky, "backend", "estimate") if sky else "off"
            save_cloud(work, output)
            job.progress("Saving results", stage="save")
            job.output = self.output / job.root.name
            output.rename(job.output)


def create_app(checkpoint=None, sky_model=None, device="cuda:0", examples_dir=None,
               output_dir=DEFAULT_OUTPUT, *, factory=None):
    def load():
        return WorldMirrorPipeline.from_pretrained(checkpoint, sky_model=sky_model, device=device)

    app = studio(WorldMirrorDemo(factory or load, output_dir, examples_dir))

    return app


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint")
    parser.add_argument("--sky-model")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--examples-dir", help="Local <category>/<scene> folders")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args(argv)
    app = create_app(args.checkpoint, args.sky_model, args.device, args.examples_dir, args.output_dir)
    uvicorn.run(app, host=args.host, port=args.port, access_log=False)


if __name__ == "__main__":
    main()
