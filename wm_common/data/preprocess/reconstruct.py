"""Build a sparse COLMAP scene from a contiguous flight of overlapping photographs."""

import argparse
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from .pack import image


def reconstruct(folder, output, limit, edge, initial_pair=None, quick=False):
    import pycolmap as col

    if edge < 320 or (limit is not None and limit < 3):
        raise ValueError("Need at least three views and a long edge of at least 320 pixels")
    if initial_pair is not None and (min(initial_pair) < 1 or len(set(initial_pair)) != 2):
        raise ValueError("Choose two distinct positive COLMAP image IDs")
    if output.exists():
        raise FileExistsError(output)
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        root = Path(scratch)
        photos = root / "photos"
        photos.mkdir()
        db = str(root / "database.db")
        shape = None
        for path in islice(paths, limit):
            rgb = image(path)
            h, w = rgb.shape[:2]
            scale = min(1, edge / max(h, w))
            size = (round(w * scale), round(h * scale))
            if shape and size != shape:
                raise ValueError("Separate flights with different image sizes")
            shape = size
            rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
            if not cv2.imwrite(str(photos / path.name), rgb[:, :, ::-1]):
                raise OSError(f"Failed to stage {path}")
        if shape is None:
            raise ValueError("No flight photos")
        col.extract_features(
            db,
            str(photos),
            camera_mode=col.CameraMode.SINGLE,
            device=col.Device.cpu,
            sift_options=col.SiftExtractionOptions(num_threads=2, max_num_features=4096),
        )
        col.match_sequential(
            db,
            device=col.Device.cpu,
            sift_options=col.SiftMatchingOptions(num_threads=2),
            matching_options=col.SequentialMatchingOptions(overlap=5),
        )
        models = root / "models"
        models.mkdir()
        options = col.IncrementalPipelineOptions(num_threads=2, min_model_size=3, extract_colors=False)
        options.mapper.init_min_tri_angle = 5.0
        if initial_pair is not None:
            options.init_image_id1, options.init_image_id2 = initial_pair
        if quick:
            options.ba_global_max_num_iterations = 15
            options.ba_global_max_refinements = 2
            options.ba_global_images_ratio = options.ba_global_points_ratio = 1.25
        results = col.incremental_mapping(db, str(photos), str(models), options=options)
        if not results:
            raise ValueError("No reconstruction. Supply more overlapping photographs")
        # pycolmap result keys can differ from on-disk model directory numbers.
        best = max(results.values(), key=lambda model: model.num_reg_images())
        selected = root / "best"
        selected.mkdir()
        best.write(str(selected))
        scene = root / "scene"
        scene.mkdir()
        col.undistort_images(str(scene), str(selected), str(photos))
        if (scene / "sparse/cameras.bin").exists():
            (scene / "sparse").rename(scene / "model")
            (scene / "sparse").mkdir()
            (scene / "model").rename(scene / "sparse/0")
        count = col.Reconstruction(str(scene / "sparse/0")).num_reg_images()
        if count != best.num_reg_images() or count < 3:
            raise ValueError("Incomplete flight reconstruction")
        scene.rename(output)
        print(f"Registered {count} views in {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--edge", type=int, default=1600)
    parser.add_argument("--initial-pair", type=int, nargs=2, help="COLMAP image IDs for initialization")
    parser.add_argument(
        "--quick", action="store_true", help="Reduce global bundle adjustment for previews"
    )
    reconstruct(**vars(parser.parse_args(argv)))
