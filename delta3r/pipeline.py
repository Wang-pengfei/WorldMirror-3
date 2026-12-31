"""Inference with a released Delta3R checkpoint or exported Delta3R weights."""

from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import hashlib
from itertools import islice
import os
import numpy as np
import torch
from PIL import Image

from wm_common.align.chunker import OVERLAP, WINDOW_SIZE
from delta3r import canonical_variant
from delta3r.weights import MODEL_SHA256, MODEL_WITH_AUX_SHA256, PREVIOUS_SAFETENSORS, resolve_checkpoint
from wm_common.utils.export import DEFAULT_FORMATS, FORMATS, export_sequence, require_glb

VARIANTS = {
    "delta3r": 47_500,
    "delta3r_v0": 70_000,
    "delta3r_legacy": 127_500,  # Historical benchmark only.
}
CHECKPOINT_HASHES = {
    "delta3r_v0": "770564448684d9a9bc6ca80ef99be9a4743b098aad06427f50f3b82407241aad",
    "delta3r_legacy": "162e7b873c2bbd5f88bdb22ae3e2adb2b6c904284d5d0800fcabd45f9f61856d",
    "delta3r": "88e8853c16c43928c9ca05f69c368df1836ae4e913029032adbe1fd8320cb1cc",
}
OUTPUT_KEYS = ("camera_poses", "camera_intrs", "depth", "depth_conf")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def identify_checkpoint(checkpoint, expected_variant=None):
    """Identify a released file before deserializing its Lightning payload."""
    expected_variant = canonical_variant(expected_variant)
    digest = sha256(checkpoint)
    known = [("delta3r", MODEL_SHA256), ("delta3r", MODEL_WITH_AUX_SHA256),
             *(("delta3r", sha) for sha in PREVIOUS_SAFETENSORS), *CHECKPOINT_HASHES.items()]
    for variant, expected_digest in known:
        if digest == expected_digest:
            if expected_variant is not None and variant != expected_variant:
                raise ValueError(
                    f"Expected checkpoint {expected_variant}, got {variant}"
                )
            return variant, digest
    raise ValueError(f"Unknown checkpoint SHA256: {digest}. See checkpoints.sha256")


def load_weights(model, checkpoint, variant, *, custom=False):
    """Strictly load inference weights; remove only named training probes."""
    variant = canonical_variant(variant)
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")
    if Path(checkpoint).suffix.lower() == ".safetensors" or Path(checkpoint).name in (
        MODEL_SHA256, MODEL_WITH_AUX_SHA256, *PREVIOUS_SAFETENSORS
    ):
        from safetensors.torch import load_file
        state = load_file(str(checkpoint), device="cpu")
        step = None if custom else VARIANTS[variant]
    else:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=custom, mmap=True)
        if not custom and payload.get("global_step") != VARIANTS[variant]:
            raise ValueError(
                f"Expected step {VARIANTS[variant]}, got {payload.get('global_step')}"
            )
        state = payload.get("state_dict", payload) if custom else payload["state_dict"]
        if state and all(key.startswith("model.") for key in state):
            state = {key.removeprefix("model."): value for key, value in state.items()}
        elif not custom or not state:
            raise ValueError(
                "Expected a model-only Lightning state_dict with model. prefixes"
            )
        step = payload.get("global_step")
    removed = []
    if variant in {"delta3r", "delta3r_legacy"}:
        for key in list(state):
            # These supervised depth probes are never called during inference.
            if key.startswith(("depth_head_aux.l16.", "depth_head_aux.l20.")):
                removed.append(key)
                del state[key]
    _load_inference_state(model, state)
    return {"step": step, "omitted_training_keys": sorted(removed)}


def _load_inference_state(model, state):
    if (
        "_camera_param_convention_code" in state
        and state["_camera_param_convention_code"].item() != 0
    ):
        raise ValueError("Expected w2c checkpoint camera parameters")
    model.load_state_dict(state, strict=True)


def _require_cuda(device):
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Delta3R requires CUDA. See docs/en/installation.md")
    torch.cuda.set_device(device)
    from wm_common.acceleration import current

    return current(device, "delta3r").backend


class Delta3RPipeline:
    @property
    def backend(self):
        from wm_common.acceleration import current
        return current(self.device, "delta3r").backend

    def __init__(self, checkpoint=None, variant=None, device="cuda:0", *, custom=False):
        variant = canonical_variant(variant)
        # Distributed evaluation supplies a fixed recipe and hashes once on rank 0.
        if checkpoint is None:
            if custom or variant not in (None, "delta3r"):
                raise ValueError("Supply a checkpoint for custom or historical weights")
            checkpoint = resolve_checkpoint()
        digest = None
        if custom:
            if variant != "delta3r":
                raise ValueError("Custom weights require the current Delta3R architecture")
            digest = sha256(checkpoint)
        elif variant is None or int(os.environ.get("RANK", "0")) == 0:
            variant, digest = identify_checkpoint(checkpoint, variant)
        self.device = torch.device(device)
        selected = _require_cuda(self.device)
        from delta3r.models.delta3r import Delta3R

        self.variant = variant
        # The historical benchmark uses the current Delta3R architecture.
        architecture = (
            "delta3r" if variant == "delta3r_legacy" else variant
        )
        self.model = Delta3R(architecture)
        self.metadata = load_weights(self.model, checkpoint, variant, custom=custom)
        self.metadata.update(variant=variant, checkpoint_sha256=digest, custom_checkpoint=custom)
        self.model = self.model.to(self.device).eval()

        self.metadata["backends"] = {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "backend": selected,
            "flash_attention_3": selected == "native",
            "fda": "triton" if selected == "native" else "torch",
        }

    @torch.no_grad()
    def __call__(
        self, images, mode="kv", *, diagnostics=None,
        window_size=WINDOW_SIZE, overlap=OVERLAP, progress=None,
    ):
        if mode not in {"kv", "vo"}:
            raise ValueError(f"Unsupported mode: {mode}")
        _validate_images(images)
        if mode == "kv":
            return self._kv(images)
        from wm_common.align import run_long_inference
        from wm_common.align.window_loop_sim3 import close_window_sim3_loop

        result = run_long_inference(
            self.model, images.cpu(), device=self.device, collect_cls=True,
            window_size=window_size, overlap=overlap, progress=progress,
        )
        result, stats = close_window_sim3_loop(
            self.model,
            images.cpu(),
            result,
            save_dir=diagnostics,
            progress=progress,
            device=self.device,
            amp=False,
        )
        geo = result.geometry
        return {
            "camera_poses": geo.c2w.cpu().unsqueeze(0),
            "camera_intrs": geo.K.cpu().unsqueeze(0),
            "depth": geo.depth.cpu().unsqueeze(0),
            "depth_conf": geo.conf.cpu().unsqueeze(0),
        }

    def _kv(self, images):
        if len(images) == 1:
            predictions = self.model({"img": images.to(self.device).unsqueeze(0)})
        else:
            predictions = self.model.forward_framewise(
                {"img": images.unsqueeze(0)},
                offload_outputs_to_cpu=True,
                output_keys=OUTPUT_KEYS,
            )
        return _cpu_predictions(predictions)

    def stream(self, *, color="rgb", width=512):
        """Open an independent KV session. Use color="bgr" for OpenCV arrays."""
        return Delta3RStream(self, color=color, width=width)

    @torch.no_grad()
    def iter_predictions(self, files, mode="kv"):
        """Stream KV inputs and predictions. Loop correction needs the whole sequence."""
        images = iter(load_images(files))
        if mode != "kv" or len(files) == 1:
            batch = torch.stack(list(images))
            predictions = self(batch, mode=mode)
            batches = [(batch.unsqueeze(0), predictions)]
        else:
            prefix = torch.stack(list(islice(images, self.model.sink_frames)))
            remaining = (image[None, None] for image in images)
            batches = self.model.iter_framewise(prefix[None], remaining)
        for batch, predictions in batches:
            predictions = _cpu_predictions(predictions)
            for i, image in enumerate(batch[0]):
                yield (
                    image,
                    {
                        key: predictions[key][0, i].cpu().float().numpy()
                        for key in OUTPUT_KEYS
                    },
                )


def _validate_images(images):
    if images.ndim != 4 or len(images) == 0 or images.shape[1] != 3:
        raise ValueError("Expected nonempty images [frames,3,height,width]")
    if any(n < 16 or n % 16 for n in images.shape[-2:]):
        raise ValueError("Image dimensions must be positive multiples of 16")
    if not torch.isfinite(images).all() or images.min() < 0 or images.max() > 1:
        raise ValueError("Images must be finite RGB values in [0,1]")


def _cpu_predictions(predictions):
    result = {key: predictions[key].cpu() for key in OUTPUT_KEYS}
    if result["depth"].ndim == 5:
        result["depth"] = result["depth"].squeeze(-1)
    return result


def _frame_results(predictions):
    batch = _cpu_predictions(predictions)
    return [
        {key: value[0, i] for key, value in batch.items()}
        for i in range(batch["depth"].shape[1])
    ]


class Delta3RStream:
    """One live sequence. Push frames in order and flush when capture ends."""

    def __init__(self, pipeline, *, color, width):
        if color not in ("rgb", "bgr"):
            raise ValueError("color must be 'rgb' or 'bgr'")
        if not isinstance(width, int) or width <= 0 or width % 16:
            raise ValueError("width must be a positive multiple of 16")
        self.pipeline = pipeline
        self.color = color
        self.width = width
        self.reset()

    def reset(self):
        """Drop buffered frames and caches, retaining the loaded weights."""
        self._pending = []
        self._state = None
        self._shape = None

    def _prepare(self, frame):
        if isinstance(frame, np.ndarray):
            if (
                frame.dtype != np.uint8
                or frame.ndim != 3
                or frame.shape[-1] != 3
                or not frame.size
            ):
                raise ValueError("Expected a nonempty uint8 array [H,W,3]")
            if self.color == "bgr":
                frame = frame[..., ::-1]
            return _resize_rgb(Image.fromarray(frame), self.width)
        if (
            not isinstance(frame, torch.Tensor)
            or frame.ndim != 3
            or frame.dtype != torch.float32
        ):
            raise ValueError("Expected a float32 tensor [3,H,W] or uint8 array [H,W,3]")
        _validate_images(frame[None])
        return frame.flip(0) if self.color == "bgr" else frame

    @torch.no_grad()
    def push(self, frame):
        """Return zero, eight or one per-frame CPU prediction dictionaries."""
        image = self._prepare(frame)
        if self._shape is not None and image.shape != self._shape:
            raise ValueError(
                "Frame dimensions changed. Reset the stream before switching resolution."
            )
        model = self.pipeline.model
        if self._state is None:
            self._shape = image.shape
            # Capture libraries may reuse the input buffer on the next read.
            self._pending.append(image.detach().clone())
            if len(self._pending) < model.sink_frames:
                return []
        try:
            if self._state is None:
                predictions, self._state = model.prefill(
                    torch.stack(self._pending)[None]
                )
                self._pending.clear()
            else:
                predictions = model.step(image[None, None], self._state)
            return _frame_results(predictions)
        except Exception:
            # The model may already have updated some layers' caches.
            self.reset()
            raise

    @torch.no_grad()
    def flush(self):
        """Emit a short clip if needed, then release all sequence state."""
        try:
            if self._pending:
                return _frame_results(self.pipeline(torch.stack(self._pending)))
            return []
        finally:
            self.reset()


def image_files(directory):
    files = sorted(
        p
        for p in Path(directory).iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if not files:
        raise ValueError(f"No images under {directory}")
    return files


def _resize_rgb(image, width):
    from torchvision.transforms.functional import to_tensor

    height = max(16, round(image.height / image.width * width / 16) * 16)
    return to_tensor(image.resize((width, height), Image.Resampling.LANCZOS))


def load_images(files):
    size = None
    for file in files:
        with Image.open(file) as source:
            image = _resize_rgb(source.convert("RGB"), 512)
        if size is not None and size != image.shape:
            raise ValueError("All frames must have the same aspect ratio")
        size = image.shape
        yield image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--checkpoint", type=Path, help="Released checkpoint with a known SHA-256")
    weights.add_argument("--custom-checkpoint", type=Path, help="Delta3R model weights or a wm_common.train checkpoint")
    parser.add_argument("--input", "--images", dest="images", required=True, type=Path,
                        help="Video or directory of ordered image frames")
    parser.add_argument("--max-frames", type=int, help="Keep the first N sampled frames")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", choices=("kv", "vo"), default="kv",
                        help="Stream frames (kv, default) or align overlapping windows with loop closure (vo)")
    parser.add_argument(
        "--export-format",
        nargs="+",
        choices=FORMATS,
        default=DEFAULT_FORMATS,
        help="Select outputs (default: frames ply svg). GLB requires the glb extra",
    )
    parser.add_argument(
        "--fps", type=float, help="Video sampling rate (default 8) or image sequence rate (default 1)"
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        help="Point confidence cutoff (GLB defaults to each frame's median, other formats keep all points)",
    )
    parser.add_argument("--point-stride", type=int, default=8)
    parser.add_argument("--max-points", type=int, default=1_000_000)
    parser.add_argument(
        "--depth-tolerance",
        type=float,
        default=None,
        help="Optional relative depth consistency threshold against the previous view",
    )
    args = parser.parse_args()
    if "glb" in args.export_format:
        try:
            require_glb()
        except RuntimeError as exc:
            parser.error(str(exc))
    if args.output.exists():
        parser.error("Output already exists; choose a new directory")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    if args.fps is not None and not (np.isfinite(args.fps) and args.fps > 0):
        parser.error("--fps must be positive and finite")
    if args.images.is_dir():
        files = image_files(args.images)[:args.max_frames]
        return _reconstruct(args, files, args.fps or 1.0)

    from delta3r.video import DEFAULT_FPS, VIDEO_TYPES, sample_video
    if not args.images.is_file() or args.images.suffix.lower() not in VIDEO_TYPES:
        parser.error("--input must be an image directory or a supported video file")
    fps = args.fps or DEFAULT_FPS
    # Keep lossless source images available through export, including COLMAP.
    with TemporaryDirectory() as tmp:
        files, timestamps = [], []
        for image, timestamp, _ in sample_video(args.images, fps, args.max_frames):
            path = Path(tmp) / f"frame_{len(files):06d}.png"
            image.save(path, compress_level=1)
            files.append(path)
            timestamps.append(timestamp)
        if len(files) > 1:
            fps = min(fps, (len(files) - 1) / timestamps[-1])
        _reconstruct(args, files, fps, timestamps)


def _reconstruct(args, files, fps, timestamps=None):
    if args.custom_checkpoint:
        pipeline = Delta3RPipeline(args.custom_checkpoint, variant="delta3r", custom=True)
    else:
        pipeline = Delta3RPipeline(args.checkpoint)
    if args.mode == "vo":
        pipeline.metadata["loop_retrieval"] = "dinov3_cls"
    export_sequence(
        args.output,
        files,
        pipeline.iter_predictions(files, args.mode),
        dict(pipeline.metadata, model="delta3r"),
        mode=args.mode,
        formats=args.export_format,
        fps=fps,
        timestamps=timestamps,
        stride=args.point_stride,
        max_points=args.max_points,
        min_confidence=args.min_confidence,
        depth_tolerance=args.depth_tolerance,
    )


if __name__ == "__main__":
    main()
