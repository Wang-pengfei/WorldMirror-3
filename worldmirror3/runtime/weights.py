"""Resolve model weights and the sky filter without writing into the source checkout."""
from pathlib import Path
from wm_common.weights import download, local_file


CHECKPOINT_DIR = Path(__file__).resolve().parents[1] / 'checkpoints'
MODEL_REPO = 'wangpengfeiatpolyu/WorldMirror-3'
MODEL_REVISION = 'b74bbf7a835b70f58b1a5287170463f69bd1c26b'
MODEL_FILE = 'model.safetensors'
SKY_REPO = 'JianyuanWang/skyseg'
SKY_REVISION = '3ba8c6df1d9ba9ff26f637c7ba9568ac11a9aa7f'


def download_checkpoint(option='--checkpoint'):
    """Fetch the pinned FP32 release, even if a different local training checkpoint exists."""
    return download(MODEL_REPO, MODEL_REVISION, MODEL_FILE, option)


def resolve_checkpoint(path=None):
    """Prefer local FP32 weights, then legacy checkpoints, then the pinned release."""
    return local_file(path, '--checkpoint', CHECKPOINT_DIR, (MODEL_FILE, 'model.ckpt')) or download_checkpoint()


def resolve_sky_model(path=None):
    """Only called for a reconstruction that actually requests sky filtering."""
    return local_file(path, '--sky-model', CHECKPOINT_DIR, ('skyseg.onnx',)) or download(
        SKY_REPO, SKY_REVISION, 'skyseg.onnx', '--sky-model')
