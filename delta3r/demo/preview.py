"""Bundled examples with complete browser previews."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "examples/videos"
VIDEOS = {
    'D09_aerial_day_city.mp4', 'D08_thean_hou_temple.mp4', 'O02_oxford_courtyard.mp4',
    'I03_indoor_restaurant.mp4', 'I12_indoor_home.mp4', 'S01_uzbekistan_oldtown_walk.mp4',
}


def examples_in(folder):
    previews = folder / "previews"
    # Wheels ship full-length previews. Explicit custom directories still
    # require their requested inputs, so missing originals remain visible.
    examples = {}
    for name in sorted(VIDEOS):
        key = name[:3]
        preview = previews / name
        video = folder / name
        if not preview.is_file() or not (previews / f"{key}.jpg").is_file():
            continue
        if video.is_file():
            examples[key] = video
        elif folder == DEMO:
            examples[key] = preview
    return examples
