"""Shared interactive reconstruction server. Run a single process per GPU."""
import asyncio
from concurrent.futures import ThreadPoolExecutor, CancelledError, Future
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import json
from io import BytesIO
from html import escape
import logging
from pathlib import Path
import re
import secrets
import shutil
from tempfile import TemporaryDirectory
from threading import Event
import time

import cv2
from PIL import Image
from fastapi import UploadFile as VideoUpload, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse
from starlette.background import BackgroundTask
from starlette.datastructures import UploadFile
import torch
from .download import deferred_sky, deferred_visibility, filtered_ply, full_archive, scene_archive
from .scene import InputError

STATIC = Path(__file__).parent / "static"
LOG = logging.getLogger("uvicorn.error")


def jpeg(image):
    out = BytesIO()
    image.convert("RGB").save(out, format="JPEG", quality=88)
    return Response(out.getvalue(), media_type="image/jpeg")


@dataclass
class Job:
    root: Path
    state: str = "queued"
    message: str = "Queued"
    result: Path | None = None
    output: Path | None = None
    cached: bool = False
    future: Future | None = None
    sky_future: Future | None = None
    visibility_future: Future | None = None
    cancel: Event = field(default_factory=Event)
    touched: float = field(default_factory=time.monotonic)
    info: dict = field(default_factory=dict)
    submitted: float = field(default_factory=time.monotonic)

    def progress(self, message, **fields):
        if self.cancel.is_set():
            raise CancelledError
        self.message = message
        self.info = {**self.info, **fields}


def studio(backend, *, preload=False):
    examples = backend.examples
    max_upload = backend.upload_mib * 1024**2
    ttl = 900 if backend.hosted else 3600
    max_jobs = 2 if backend.hosted else 8
    jobs = {}
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=backend.name)
    pipe = None

    def load_model():
        nonlocal pipe
        if pipe is None:
            pipe = backend.load()

    def prepare():
        try:
            load_model()
        except Exception:
            # A later request can retry after the user fixes the installation.
            LOG.exception("Could not preload the model. Check the checkpoint and GPU setup.")

    async def expire():
        while True:
            await asyncio.sleep(60)
            for key, job in list(jobs.items()):
                if job.state in {"ready", "failed", "cancelled"} and time.monotonic()-job.touched > ttl:
                    jobs.pop(key)
                    shutil.rmtree(job.root, ignore_errors=True)

    @asynccontextmanager
    async def lifespan(app):
        cv2.setNumThreads(1)
        with TemporaryDirectory(prefix=backend.name + "-") as tmp:
            app.state.tmp = Path(tmp)
            cleanup = asyncio.create_task(expire())
            app.state.preload = pool.submit(prepare) if preload else None
            try:
                yield
            finally:
                cleanup.cancel()
                for job in jobs.values():
                    job.cancel.set()
                pool.shutdown(wait=True)
                jobs.clear()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.jobs = jobs
    app.state.examples = examples

    def run(job, paths, example, options, fresh):
        try:
            job.state = "running"
            start = time.monotonic()
            job.progress("Loading model", stage="model", queue_s=start-job.submitted)
            load_model()
            target = backend.cache_path(pipe, paths, options) if example and not fresh else None
            job.cached = target is not None and target.is_dir()
            processing = 0.0
            if target is None:
                target = job.root / "result"
            if not job.cached:
                processing_start = time.monotonic()
                target.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(dir=target.parent) as tmp:
                    work = Path(tmp)
                    backend.predict(pipe, paths, options, work, job)
                    job.progress("Saving reconstruction", stage="save")
                    work.rename(target)
                processing = time.monotonic() - processing_start
            job.output = job.output or target / "results"
            job.progress("Ready", stage="ready", processing_s=processing)
            if (target / "pixels.bin").exists():
                job.info["sky_ready"] = json.loads((target / "scene.json").read_text())["skyReady"]
            job.result = target
            job.state = "ready"
        except CancelledError:
            job.state = "cancelled"
        except InputError as exc:
            job.message, job.state = str(exc), "failed"
        except torch.cuda.OutOfMemoryError:
            job.message, job.state = "GPU memory exhausted. Reduce the sampling rate or use fewer frames.", "failed"
        except Exception:
            LOG.exception("Reconstruction failed")
            job.message, job.state = "Reconstruction failed. Check the server log.", "failed"
        finally:
            if job.state != "ready":
                shutil.rmtree(job.root, ignore_errors=True)
                torch.cuda.empty_cache()
            job.touched = time.monotonic()
            shutil.rmtree(job.root / "inputs", ignore_errors=True)

    @app.middleware("http")
    async def validate(request: Request, call_next):
        if request.method in ("POST", "DELETE"):
            if request.headers.get("x-studio", request.headers.get("x-delta3r")) != "1":
                return HTMLResponse("Missing application header", status_code=403)
        if request.method == "POST":
            length = request.headers.get("content-length", "")
            if not length.isdecimal() or int(length) > max_upload:
                return HTMLResponse(f"Upload exceeds {max_upload // 1024**2} MiB", status_code=413)
        return await call_next(request)

    @app.post("/api/preview")
    def sample(file: VideoUpload, fps: float, frames: int):
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in backend.video_types or not file.size or file.size > backend.file_limit:
            raise HTTPException(400, f"Choose a video up to {backend.file_limit // 1024**2} MiB.")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / ("input" + suffix)
            with path.open("wb") as out:
                shutil.copyfileobj(file.file, out)
            try:
                images = backend.sample_video([path], fps, frames)
            except InputError as exc:
                raise HTTPException(400, str(exc)) from None
        sheet = Image.new("RGB", (4 * 192, ((len(images) + 3) // 4) * 108))
        for i, image in enumerate(images):
            image.thumbnail((192, 108))
            sheet.paste(image, ((i % 4) * 192 + (192-image.width)//2, (i//4)*108 + (108-image.height)//2))
        return jpeg(sheet)

    @app.post("/api/jobs", status_code=202)
    async def submit(request: Request):
        # The request byte limit still applies to the entire multipart body.
        async with request.form(max_files=backend.max_files) as form:
            return await enqueue(form)

    async def enqueue(form):
        example = form.get("example", "")
        files = form.getlist("files")
        fresh = form.get("fresh", "false") in ("true", "True", "1")
        if not isinstance(example, str):
            raise HTTPException(400, "Invalid reconstruction options.")
        if not all(isinstance(f, UploadFile) for f in files):
            raise HTTPException(400, "Expected uploaded files.")
        try:
            options = backend.options(form)
        except (ValueError, TypeError, OverflowError):
            raise HTTPException(400, "Invalid reconstruction settings.") from None
        if bool(example) == bool(files):
            raise HTTPException(400, "Choose one input.")
        if example and example not in examples:
            raise HTTPException(400, "Unknown example.")
        suffixes = [Path(f.filename or "").suffix.lower() for f in files]
        if files and not (len(files) == 1 and suffixes[0] in backend.video_types
                          or set(suffixes) <= backend.image_types):
            raise HTTPException(400, "Choose one video or a set of supported images.")
        if any(f.size and f.size > backend.file_limit for f in files):
            raise HTTPException(413, "File exceeds the per-file limit.")
        if sum(j.state in {"queued", "running"} for j in jobs.values()) >= max_jobs:
            raise HTTPException(429, "Queue full. Try again later.")
        key = secrets.token_hex(16)
        job = jobs[key] = Job(app.state.tmp / key, info={"stage": "queued", "done": 0})
        try:
            # Cached examples also need a private workspace for masks and downloads.
            job.root.mkdir()
            if example:
                paths = backend.example_paths(example, options)
            else:
                inputs = job.root / "inputs"
                inputs.mkdir()
                paths = []
                for i, upload in enumerate(files):
                    path = inputs / f"{i:06d}{suffixes[i]}"
                    with path.open("wb") as out:
                        while chunk := await upload.read(1024**2):
                            out.write(chunk)
                    paths.append(path)
            if app.state.preload is not None and not app.state.preload.done():
                job.progress("Loading model", stage="model")
            job.submitted = time.monotonic()
            job.future = pool.submit(run, job, paths, example, options, fresh)
        except BaseException:
            jobs.pop(key)
            shutil.rmtree(job.root, ignore_errors=True)
            raise
        return {"id": key}

    def lookup(key):
        job = jobs.get(key)
        if job is None:
            raise HTTPException(404, "Job expired or unknown.")
        job.touched = time.monotonic()
        return job

    @app.get("/api/jobs/{key}")
    async def status(key: str):
        job = lookup(key)
        return dict(state=job.state, message=job.message, cached=job.cached, **job.info)

    @app.delete("/api/jobs/{key}")
    async def cancel(key: str):
        job = lookup(key)
        if job.state in {"ready", "failed", "cancelled"}:
            return {"cancelled": job.state == "cancelled"}
        job.cancel.set()
        if job.future and job.future.cancel():
            job.state = "cancelled"
            shutil.rmtree(job.root, ignore_errors=True)
        return {"cancelled": True}

    @app.post("/api/jobs/{key}/sky")
    async def sky_mask(key: str):
        job = lookup(key)
        if job.state != "ready" or job.info.get("sky_ready", True):
            raise HTTPException(409, "Sky segmentation is not pending.")
        if job.sky_future is None or job.sky_future.done():
            job.sky_future = pool.submit(lambda: deferred_sky(job, backend.segmenter(pipe)))
        mask = await asyncio.shield(asyncio.wrap_future(job.sky_future))
        return Response(mask, media_type="application/octet-stream")

    @app.post("/api/jobs/{key}/visibility")
    async def visibility_mask(key: str):
        job = lookup(key)
        if job.state != "ready":
            raise HTTPException(409, "Wait for reconstruction to finish.")
        if job.visibility_future is None or job.visibility_future.done():
            job.visibility_future = pool.submit(deferred_visibility, job, getattr(pipe, "device", "cuda:0"))
        mask = await asyncio.shield(asyncio.wrap_future(job.visibility_future))
        return Response(mask, media_type="application/octet-stream")

    @app.get("/api/jobs/{key}/download")
    def download(key: str, confidence: int = 0, sky: bool = True, edges: bool = True):
        job = lookup(key)
        if job.state != "ready":
            raise HTTPException(409, "Wait for reconstruction to finish.")
        if not 0 <= confidence <= 99:
            raise HTTPException(400, "Invalid confidence filter.")
        return Response(scene_archive(job.result, confidence, sky, edges, backend.name), media_type="application/zip",
                        headers={"Content-Disposition": f'attachment; filename="{backend.name}-preview.zip"',
                                 "Cache-Control": "private, no-store"})

    @app.get("/api/jobs/{key}/filtered.ply")
    def cloud(key: str, confidence: int = 0, sky: bool = True, edge_steps: int = 6, visibility: bool = False):
        return files(key, "pointcloud.ply", confidence, sky, edge_steps, visibility)

    @app.get("/api/jobs/{key}/files/{name}")
    def files(key: str, name: str, confidence: int = 0, sky: bool = False,
              edge_steps: int = 0, visibility: bool = False):
        job = lookup(key)
        if job.state != "ready":
            raise HTTPException(409, "Wait for reconstruction to finish.")
        if name not in {"results.zip", "pointcloud.ply", "cameras.npz"}:
            raise HTTPException(404)
        headers = {"Cache-Control": "private, no-store"}
        if name == "cameras.npz":
            path = job.output / name
            if path.is_symlink() or not path.is_file():
                raise HTTPException(404)
            return FileResponse(path, filename=name, headers=headers)
        if not 0 <= confidence <= 99 or not 0 <= edge_steps <= 30:
            raise HTTPException(400, "Invalid filter.")
        if sky and not job.info.get("sky_ready", True) and not (job.root / "sky.bin").exists():
            raise HTTPException(409, "Enable sky filtering first.")
        if visibility and not (job.root / "visibility.bin").exists():
            raise HTTPException(409, "Enable multi-view filtering first.")
        # Isolate concurrent downloads and never rewrite a cached reconstruction.
        tmp = TemporaryDirectory(dir=job.root)
        try:
            path = Path(tmp.name) / "pointcloud.ply"
            filters = filtered_ply(job, path, confidence, sky, edge_steps, visibility)
            if name == "results.zip":
                path = full_archive(job.output, path.parent / name, ply=path, filters=filters)
            return FileResponse(path, filename=name, headers=headers, background=BackgroundTask(tmp.cleanup))
        except Exception:
            tmp.cleanup()
            raise

    @app.get("/api/jobs/{key}/{name}")
    async def result(key: str, name: str):
        job = lookup(key)
        match = re.fullmatch(r"(?:block-(\d+)\.bin|scene-(\d+)\.jpg)", name)
        if (match and job.state in {"running", "ready"}
                and int(match[1] or match[2]) < job.info.get("blocks", 0)):
            return FileResponse(job.root / "stream" / name, headers={"Cache-Control": "private, no-store"})
        if (job.state != "ready" or not re.fullmatch(r"scene(?:\.json|\.bin|-\d+\.jpg)", name)
                or not (job.result / name).is_file()):
            raise HTTPException(404)
        return FileResponse(job.result / name, headers={"Cache-Control": "private, no-store"})

    @app.get("/")
    async def home():
        html = (STATIC / "index.html").read_text()
        config = escape(json.dumps(backend.gallery()), quote=True)
        codes = escape(" ".join(sorted(examples)), quote=True)
        attrs = f'data-live data-scenes="{codes}" data-model="{backend.name}" data-gallery="{config}"'
        if backend.hosted:
            attrs += " data-hosted"
        for key, value in backend.brand.items():
            html = html.replace("{{" + key + "}}", escape(value))
        return HTMLResponse(html.replace('<html lang="en">', f'<html lang="en" {attrs}>'))

    @app.get("/{name}")
    def asset(name: str):
        if name in {"app.js", "style.css", "viewer.js", backend.name + ".svg"}:
            return FileResponse(STATIC / name)
        if name in {"three.min.js", "OrbitControls.js"}:
            return FileResponse(STATIC / "vendor" / name)
        return backend.preview(name)

    return app
