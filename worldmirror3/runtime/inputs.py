"""Bounded image selection and uniform video sampling."""
from pathlib import Path
import json
from PIL import Image
from .video import video_to_image_frames

IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff'}
VIDEO_SUFFIXES = {'.mp4', '.avi', '.mov', '.webm', '.gif'}


def prepare_input(input_path, temp_dir, config):
    """Return local image paths and shareable metadata without input paths or names."""
    if isinstance(input_path, (list, tuple)):
        img_paths = [Path(p).expanduser() for p in input_path[:config.max_frames]]
        metadata = {'algorithm': 'image_order', 'source': 'image_list'}
    else:
        input_path = Path(input_path).expanduser()
        if input_path.is_dir():
            img_paths = sorted((p for p in input_path.iterdir()
                                if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
                               key=lambda p: p.name)[:config.max_frames]
            metadata = {'algorithm': 'image_order', 'source': 'image_directory'}
        elif input_path.is_file() and input_path.suffix.lower() in VIDEO_SUFFIXES:
            frames_dir = Path(temp_dir) / 'frames'
            frames_dir.mkdir(parents=True, exist_ok=True)
            img_paths = [Path(p) for p in video_to_image_frames(
                str(input_path), str(frames_dir), fps=config.fps,
                max_frames=config.max_frames)]
            if not img_paths:
                raise ValueError(f'No frames decoded from {input_path}')
            metadata = json.loads((frames_dir / 'frame_metadata.json').read_text())
            metadata['source'] = 'video'
            metadata['video_strategy'] = 'old'
            return [str(p) for p in sorted(img_paths)], metadata
        elif input_path.is_file() and input_path.suffix.lower() in IMAGE_SUFFIXES:
            img_paths = [input_path]
            metadata = {'algorithm': 'image_order', 'source': 'image'}
        else:
            raise ValueError(f'Input must be an image, image directory or video: {input_path}')
    if not img_paths:
        raise ValueError('No input images found')
    for p in img_paths:
        if not p.is_file() or p.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f'Expected an image file: {p}')
    metadata['frame_indices'] = list(range(len(img_paths)))
    metadata['frame_times'] = [i / config.fps for i in range(len(img_paths))]
    metadata['max_frames'] = config.max_frames
    return [str(p) for p in img_paths], metadata


def compute_adaptive_target_size(img_paths, max_target_size, patch_size=16):
    """Compute inference resolution = min(first image's longest edge, max_target_size).

    Rounds down to a multiple of ``patch_size`` and never upsamples small images.
    """
    with Image.open(img_paths[0]) as image:
        longest_edge = max(image.size)
    effective = min(longest_edge, max_target_size) // patch_size * patch_size
    return max(effective, patch_size * 2)
