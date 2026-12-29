from dataclasses import dataclass
from typing import List
import torch
from .chunker import OVERLAP, WINDOW_SIZE, plan_chunks
from .chunk_infer import ChunkResult, run_chunked_inference
from .frames import FrameGeometry
from .sim3 import Sim3
from .window import WindowAlignConfig, align_windows_pairwise


@dataclass
class LongInferenceResult:
    geometry: FrameGeometry
    chunks: List[ChunkResult]
    chunk_sim3: List[Sim3]
    depth_scale: torch.Tensor
    depth_shift: torch.Tensor
    stats: dict
    frame_cls: torch.Tensor | None = None

    @property
    def num_frames(self):
        return self.geometry.num_frames


@torch.no_grad()
def run_long_inference(
    model, images, *, device, collect_cls=False,
    window_size=WINDOW_SIZE, overlap=OVERLAP, progress=None,
):
    n = len(images)
    if n == 0:
        raise ValueError("Empty image sequence")
    specs = plan_chunks(n, window_size, overlap)
    # Capture pre-fusion features during the native pass only, never on loop re-inference.
    frame_cls = None
    captured = []

    def capture_cls(module, inputs, output):
        captured.append(output["x_norm_clstoken"].detach().float().cpu())

    handle = None
    if collect_cls:
        encoder = model.visual_geometry_transformer.aggregator.patch_embed
        handle = encoder.register_forward_hook(capture_cls)
    try:
        chunks = run_chunked_inference(
            model, images, specs, device=device, amp=False, store_device="cpu",
            progress=progress or print,
        )
    finally:
        if handle is not None:
            handle.remove()
    if collect_cls:
        if len(captured) != len(specs):
            raise RuntimeError("Expected one DINOv3 CLS batch per window")
        frame_cls = captured[0].new_empty(n, captured[0].shape[-1])
        for spec, tokens in zip(specs, captured):
            if tokens.shape != (spec.size, frame_cls.shape[-1]):
                raise RuntimeError("DINOv3 CLS batch does not match the window")
            # As in geometry stitching, the later window owns overlapping frames.
            frame_cls[spec.indices] = tokens
    if len(chunks) == 1:
        transforms = [Sim3.identity()]
        geometry = FrameGeometry.from_chunks(
            chunks, transforms, num_frames=n, device=device
        )
        scale = torch.ones(n, device=geometry.depth.device)
        shift = torch.zeros(n, device=geometry.depth.device)
        stats = {"assembled": False, "num_frames": n, "num_chunks": 1}
    else:
        if progress:
            progress("Aligning windows")
        geometry, transforms, scale, shift, stats = align_windows_pairwise(
            chunks, WindowAlignConfig(device=str(device), verbose=False), num_frames=n
        )
    return LongInferenceResult(
        geometry, chunks, transforms, scale, shift, stats, frame_cls=frame_cls
    )
