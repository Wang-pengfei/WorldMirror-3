"""Direct or overlapping-chunk single-GPU inference."""
import time
import torch
from worldmirror3.runtime.images import prepare_images_to_tensor
from .artifacts import clear_request_state, to_cpu_float


@torch.no_grad()
def direct_inference(model, imgs, device):
    """Run a single forward pass over all frames."""
    imgs = imgs.to(device)
    use_amp = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    try:
        with torch.amp.autocast('cuda', enabled=use_amp, dtype=torch.bfloat16):
            predictions = model(views={'img': imgs}, cond_flags=[0, 0, 0])
        return to_cpu_float(predictions), to_cpu_float(imgs)
    finally:
        clear_request_state(model)


def run_inference(model, img_paths, target_size, config, device):
    """Run direct inference, or chunked inference followed by geometric alignment."""
    imgs = prepare_images_to_tensor(img_paths, target_size=target_size,
                                    resize_strategy='crop', patch_size=16)
    return predict_tensor(model, imgs, config, device)


def _window_loop(model, images, config, device, diagnostics):
    from wm_common.align import run_long_inference
    from wm_common.align.window_loop_sim3 import close_window_sim3_loop

    class Adapter:
        visual_geometry_transformer = model.visual_geometry_transformer

        def __call__(self, views):
            amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                return model(views=views, cond_flags=[0, 0, 0], is_inference=True)

    adapter = Adapter()
    try:
        result = run_long_inference(adapter, images, device=device, collect_cls=True,
                                    window_size=config.chunk_size, overlap=config.overlap)
        result, info = close_window_sim3_loop(adapter, images, result, save_dir=diagnostics,
                                             device=device, amp=False)
        return result.geometry.to("cpu"), len(result.chunks), info["num_loop_edges"]
    finally:
        clear_request_state(model)


def _predictions(geometry):
    return {
        'depth': geometry.depth.unsqueeze(0).unsqueeze(-1).detach(),
        'depth_conf': geometry.conf.unsqueeze(0).detach(),
        'camera_poses': geometry.c2w.unsqueeze(0).detach(),
        'camera_intrs': geometry.K.unsqueeze(0).detach(),
    }


def predict_tensor(model, imgs, config, device, diagnostics=None):
    """Use the same preprocessed [1, S, C, H, W] tensor for every alignment mode."""
    n = imgs.shape[1]
    started = time.perf_counter()
    if not config.align or n <= config.chunk_size:
        predictions, imgs = direct_inference(model, imgs, device)
        return predictions, imgs, {'num_frames': n, 'num_chunks': 1,
                                   'assembled': False, 'inference_seconds': time.perf_counter() - started}
    geometry, chunks, edges = _window_loop(model, imgs[0], config, device, diagnostics)
    return _predictions(geometry), imgs, {
        "num_frames": n, "num_chunks": chunks, "assembled": True,
        "method": "vo", "num_loop_edges": edges,
        "chunk_size": config.chunk_size, "overlap": config.overlap,
        "inference_seconds": time.perf_counter() - started,
    }
