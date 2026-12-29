"""Cached SkySeg provider selection shared by both reconstruction models."""
from functools import lru_cache
import os
from pathlib import Path

import cv2


def sky_provider(device):
    provider = os.environ.get('SKYSEG_PROVIDER', 'auto').strip().lower()
    if provider not in ('auto', 'cpu', 'cuda'):
        raise ValueError('SKYSEG_PROVIDER must be auto, cpu or cuda')
    if provider == 'auto' and device.type == 'cpu':
        provider = 'cpu'
    return provider


@lru_cache(maxsize=4)
def get_sky_session(model_path, provider, device_id, algorithm='DEFAULT'):
    """Create and cache an ONNX Runtime session for the sky segmentation model."""
    import onnxruntime
    cv2.setNumThreads(int(os.environ.get('WORLDMIRROR_CV_THREADS', '4')))
    if not Path(model_path).is_file():
        raise FileNotFoundError(f'Sky segmentation model missing: {model_path}; provide --sky-model')
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = int(os.environ.get('SKYSEG_THREADS', '4'))
    options.inter_op_num_threads = 1
    providers = ['CPUExecutionProvider']
    if provider != 'cpu' and 'CUDAExecutionProvider' in onnxruntime.get_available_providers():
        providers = [('CUDAExecutionProvider', {'device_id': device_id, 'use_tf32': 0, 'cudnn_conv_algo_search': algorithm,
                      'cudnn_conv_use_max_workspace': '0', 'arena_extend_strategy': 'kSameAsRequested', 'gpu_mem_limit': 2 * 1024 ** 3}), 'CPUExecutionProvider']
    elif provider == 'cuda':
        raise RuntimeError(
            'SKYSEG_PROVIDER=cuda requires onnxruntime-gpu with CUDAExecutionProvider')
    try:
        session = onnxruntime.InferenceSession(model_path, sess_options=options, providers=providers)
    except Exception:
        if provider != 'auto' or len(providers) == 1:
            raise
        # ORT may advertise CUDA even when a required CUDA/cuDNN library is missing.
        print('[SkySeg] CUDA initialization failed; retrying on CPU.')
        return get_sky_session(model_path, 'cpu', device_id)
    active = session.get_providers()[0]
    if provider == 'cuda' and active != 'CUDAExecutionProvider':
        raise RuntimeError(
            f'CUDA sky segmentation initialization failed; active provider is {active}')
    print(
        f'[SkySeg] Cached ONNX session: {active}, device={device_id}, threads={options.intra_op_num_threads}')
    if active == 'CUDAExecutionProvider':
        print(f'[SkySeg] CUDA options: algorithm={algorithm}, arena=kSameAsRequested, limit=2 GiB, TF32=off')
    if provider == 'auto' and active == 'CPUExecutionProvider':
        print('[SkySeg] CUDA provider unavailable; using CPU. Install the tested onnxruntime-gpu package for GPU postprocessing.')
    return session
