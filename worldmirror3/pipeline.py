"""Single-GPU WorldMirror3 reconstruction from images or video."""
import argparse
import gc
from pathlib import Path
import sys
import tempfile
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from wm_common.utils.export import DEFAULT_FORMATS, FORMATS, require_glb
from worldmirror3.runtime import weights
from worldmirror3.runtime.config import InferenceConfig, MAX_VIEWS, MAX_VIDEO_SECONDS
from worldmirror3.runtime.inputs import prepare_input, compute_adaptive_target_size
from worldmirror3.runtime.artifacts import clear_request_state, write_json


class WorldMirrorPipeline:
    """WorldMirror3 inference pipeline.

    The model stays resident on one CUDA device and reconstructions run one at a time.
    """

    @property
    def backend(self):
        from wm_common.acceleration import current
        return current(self.device, "worldmirror3").backend

    def __init__(self, model, device, sky_model, config=None):
        self.model = model
        self.device = torch.device(device)
        if self.device.type != 'cuda':
            raise ValueError('WorldMirror3 requires one CUDA GPU')
        if self.device.index is None:
            self.device = torch.device('cuda', torch.cuda.current_device())
        self.sky_model = sky_model
        self.config = config or InferenceConfig()
        self._lock = threading.Lock()
        self.last_result = None

    @classmethod
    def from_pretrained(cls, checkpoint=None, *, sky_model=None, device='cuda:0', config=None):
        """Load local or Hub weights. Resolve the sky model only on requests that use it."""
        from worldmirror3.runtime.model import load_model
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable; run in a CUDA-enabled PyTorch environment')
        device = torch.device(device)
        if device.type != 'cuda':
            raise ValueError('WorldMirror3 requires one CUDA GPU')
        checkpoint = weights.resolve_checkpoint(checkpoint)
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.cuda.device(device):
            model = load_model(checkpoint, device)
        return cls(model, device, sky_model, config)

    def __call__(self, input_path, output_path=None, *, config=None):
        """Reconstruct ``input_path`` and return the output directory."""
        from worldmirror3.runtime.inference import run_inference
        from worldmirror3.runtime.masks import compute_filter_mask, compute_sky_mask
        from worldmirror3.runtime.output import save_results
        config = config or self.config
        if not isinstance(config, InferenceConfig):
            raise TypeError('config must be an InferenceConfig')
        outdir = Path(output_path) if output_path else ROOT / 'outputs' / uuid.uuid4().hex[:12]
        if outdir.exists() and any(outdir.iterdir()):
            raise FileExistsError(f'Output directory is not empty: {outdir}')
        with self._lock, torch.cuda.device(self.device):
            started = time.perf_counter()
            # A cached demo pipeline can alternate between requests with and
            # without sky filtering. Disabled requests must not touch the ONNX file.
            if config.sky_filter:
                self.sky_model = weights.resolve_sky_model(self.sky_model)
            with tempfile.TemporaryDirectory(prefix='worldmirror3-') as temp_dir:
                img_paths, metadata = prepare_input(input_path, temp_dir, config)
                effective = compute_adaptive_target_size(img_paths, config.target_size)
                try:
                    predictions, imgs, alignment = run_inference(
                        self.model, img_paths, effective, config, self.device)
                    _, S, _, H, W = imgs.shape
                    mask_started = time.perf_counter()
                    sky_mask = compute_sky_mask(img_paths, H, W, S, self.sky_model,
                                                self.device) if config.sky_filter else None
                    filter_mask = compute_filter_mask(
                        predictions['depth'][0, ..., 0].numpy(), sky_mask, config.edge_threshold)
                    mask_seconds = time.perf_counter() - mask_started
                    result = save_results(predictions, imgs, img_paths, outdir, config,
                                          filter_mask, self.device, timestamps=metadata.get("frame_times"))
                    metadata.update(num_frames=S, processed_width=W, processed_height=H,
                                    effective_target_size=effective)
                    write_json(outdir / 'frame_metadata.json', metadata)
                    write_json(outdir / 'alignment.json', alignment)
                    result.update(config=config.to_dict(), num_frames=S, processed_size=[W, H],
                                  confidence_filter=False, reference_excluded_frames=[],
                                  mask_seconds=mask_seconds, total_seconds=time.perf_counter() - started)
                    write_json(outdir / 'run.json', result)
                    self.last_result = result
                    summary = f", {result['points']:,} points" if "ply" in config.export_format else ""
                    print(f"[Done] {S} frames{summary} -> {outdir}")
                    return str(outdir.resolve())
                finally:
                    clear_request_state(self.model)
                    gc.collect()
                    torch.cuda.empty_cache()

    def close(self):
        """Release the model and cached GPU memory."""
        clear_request_state(self.model)
        self.model = None
        gc.collect()
        with torch.cuda.device(self.device):
            torch.cuda.empty_cache()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, help='Image, image directory, or video')
    parser.add_argument('--output', help='New output directory (default: outputs/<unique id>)')
    parser.add_argument('--export-format', nargs='+', choices=FORMATS, default=DEFAULT_FORMATS,
                        help='Select outputs (default: frames ply svg). GLB requires the glb extra')
    parser.add_argument('--checkpoint', help='Local .safetensors or .ckpt (default: checkpoints/ then Hugging Face)')
    parser.add_argument('--sky-model', help='Local skyseg.onnx (default: checkpoints/ then Hugging Face)')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--target-size', type=int, default=768)
    parser.add_argument('--fps', type=float, default=2.)
    parser.add_argument('--max-frames', type=int, default=InferenceConfig.max_frames,
                        help=f'Use the first 1–{MAX_VIEWS} views (videos stop at {MAX_VIDEO_SECONDS:g} s)')
    parser.add_argument('--chunk-size', type=int, default=64)
    parser.add_argument('--overlap', type=int, default=16)
    parser.add_argument('--no-align', dest='align', action='store_false')
    parser.add_argument('--no-sky-filter', dest='sky_filter', action='store_false')
    parser.add_argument('--edge-threshold', type=float, default=.03,
                        help='0 disables depth-edge filtering')
    parser.add_argument('--no-visibility-filter', dest='visibility_filter', action='store_false')
    parser.add_argument('--visibility-conflict-ratio', type=float, default=1.)
    parser.add_argument('--voxel-size', type=float, default=.002)
    parser.add_argument('--max-points', type=int, default=2_000_000)
    args = parser.parse_args(argv)
    if "glb" in args.export_format:
        try:
            require_glb()
        except RuntimeError as exc:
            parser.error(str(exc))
    return args


def main(argv=None):
    args = parse_args(argv)
    config = InferenceConfig(**{name: getattr(args, name)
                             for name in InferenceConfig.__dataclass_fields__})
    pipeline = WorldMirrorPipeline.from_pretrained(args.checkpoint, sky_model=args.sky_model,
                                                   device=args.device, config=config)
    try:
        pipeline(args.input, args.output)
    finally:
        pipeline.close()


if __name__ == '__main__':
    main()
