"""Ordered examples, upload validation and CPU-only previews for the browser demo."""
from hashlib import sha256
from pathlib import Path
import tempfile

from huggingface_hub import snapshot_download
from PIL import Image

from wm_common.demo.scene import InputError
from worldmirror3.runtime.config import InferenceConfig, MAX_VIEWS
from worldmirror3.runtime.inputs import IMAGE_SUFFIXES, VIDEO_SUFFIXES, prepare_input
from worldmirror3.runtime.images import load_rgb_image


PREVIEW_LIMIT = 12
MAX_FILE_BYTES = 256 * 1024**2
MAX_TOTAL_BYTES = 512 * 1024**2
AERIAL = "Aerial"
EXAMPLES = {
    "Valley": 11, AERIAL: 100, "Messy_Room": 32, "Room_Cat": 8,
    "Tree_Building": 32, "Statue_Face": 32,
}
# Zero-based poster indices only. The model always receives the original sequence.
COVERS = {AERIAL: 85, "Messy_Room": 4}


def aerial_images():
    """Fetch only the public RGB inputs, never the source cameras, geometry or renders."""
    names = [f"examples/aerial/1/images/frame_{i:04d}.png" for i in range(EXAMPLES[AERIAL])]
    root = Path(snapshot_download(
        "ritianyu/SplatAnything_Demo", repo_type="dataset", token=False,
        revision="360fcaa98af2b9f1b8539d550365b3910d9206ba", allow_patterns=names, max_workers=6,
    ))
    # Keep the .png snapshot paths, not the extensionless Hub cache blob names.
    paths = [root / name for name in names]
    hashes = "".join(sha256(p.read_bytes()).hexdigest() for p in paths)
    if sha256(hashes.encode()).hexdigest() != "5dea30cfeb9ebcca1fe06e17b428ade1dbd7b04fbc8f6b803d50f0efe420fe63":
        raise ValueError("Unexpected Aerial image sequence")
    return [str(p) for p in paths]


def _images(folder):
    # Match directory inference and the Space's input order, not natural sorting.
    return [str(p) for p in sorted(folder.iterdir())
            if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file() and not p.is_symlink()]


def example_scenes(directory=None):
    """Only the default gallery uses the Hub. Custom roots contain category/scene folders."""
    scenes = {}
    if directory is not None:
        root = Path(directory).expanduser().resolve()
        for folder in sorted(root.glob('*/*')):
            if folder.relative_to(root).parts == ('videos', 'previews'):
                continue
            if folder.is_dir() and folder.resolve() == folder and (files := _images(folder)):
                scenes[f'{folder.parent.name} / {folder.name}'] = files[:MAX_VIEWS]
        return scenes

    root = Path(__file__).resolve().parents[2] / "examples"
    for name, count in EXAMPLES.items():
        category = "realistic"
        if name == AERIAL:
            try:
                scenes[name] = aerial_images()
                continue
            except Exception as exc:
                # Keep the same gallery slots without applying Aerial settings to Palace.
                print(f"Aerial example unavailable ({type(exc).__name__})", flush=True)
                category, name, count = "stylistic", "Palace", 3
        folder = root / category / name
        if folder.is_dir() and not folder.is_symlink() and len(files := _images(folder)) == count:
            scenes[name] = files
    return scenes


def thumbnail(path, size=512):
    """Give the browser small, metadata-free pixels without exposing the input directories."""
    image = load_rgb_image(path)
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    return image


def resolve_uploads(files):
    if not files:
        raise ValueError("Upload images or one video first.")
    paths = [str(f if isinstance(f, (str, Path)) else f.name) for f in files]
    suffixes = {Path(p).suffix.lower() for p in paths}
    if suffixes & VIDEO_SUFFIXES:
        if len(paths) != 1:
            raise ValueError("Upload one video or a set of images, not both.")
        return paths[0]
    if not suffixes <= IMAGE_SUFFIXES:
        raise ValueError("Unsupported file type.")
    return paths


def check_source(files):
    try:
        source = resolve_uploads(files)
    except ValueError as exc:
        raise InputError(str(exc)) from None
    paths = [source] if isinstance(source, str) else source
    if len(paths) > MAX_VIEWS:
        raise InputError(f"Upload up to {MAX_VIEWS} images.")
    try:
        sizes = [Path(p).stat().st_size for p in paths]
    except OSError:
        raise InputError("Input unavailable. Please upload the scene again.") from None
    if max(sizes) > MAX_FILE_BYTES or sum(sizes) > MAX_TOTAL_BYTES:
        raise InputError("Upload up to 256 MiB per file and 512 MiB in total.")
    if isinstance(source, list):
        try:
            for file in source:
                with Image.open(file) as im:
                    if im.width * im.height > 40_000_000 or min(im.size) < 32:
                        raise ValueError
                    im.verify()
        except (Image.DecompressionBombError, ValueError, OSError, SyntaxError):
            raise InputError("Use valid images at least 32 pixels on each side and at most 40 megapixels.") from None
    return source


def preview_video(files, fps, frames):
    """Use the inference sampler, with a smaller output cap and no GPU work."""
    source = check_source(files)
    if not isinstance(source, str) or not .25 <= fps <= 12 or not 1 <= frames <= MAX_VIEWS:
        raise InputError("Select a video and check the sampling settings.")
    config = InferenceConfig(fps=float(fps), max_frames=min(int(frames), PREVIEW_LIMIT))
    with tempfile.TemporaryDirectory(prefix="wm3-preview-") as folder:
        try:
            paths, _ = prepare_input(source, folder, config)
            return [thumbnail(p, 768) for p in paths]
        except (ValueError, OSError, RuntimeError):
            raise InputError("Could not preview this video. Try an MP4 file.") from None
