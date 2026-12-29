"""Locate Delta3R inference weights without importing CUDA extensions."""
from pathlib import Path

from wm_common.weights import download, local_file

CHECKPOINT_DIR = Path(__file__).resolve().parents[1] / "checkpoints"
MODEL_REPO = "TeslaYang123/Delta3R"
MODEL_REVISION = "3e22b05b06e8849f450bea8321aef9ba3959e90a"
MODEL_FILE = "model.safetensors"
MODEL_SHA256 = "5c3877b14e22098f1ac96203d705f8adbaf579cf25408cdf97e0e8b3ea190ed8"
MODEL_WITH_AUX_SHA256 = "9ea49212c070a5b3437d58661b19d819c941292c2c2d517bb1f4e78c3b5736ba"


def download_training_checkpoint():
    return download(MODEL_REPO, MODEL_REVISION, "model_with_aux.safetensors", "train.pretrained")


def resolve_checkpoint(path=None):
    found = local_file(path, "--checkpoint", CHECKPOINT_DIR,
                       ("delta3r.safetensors", "delta3r.ckpt",
                        "delta3r_balance.safetensors", "delta3r_balance.ckpt"))
    if found:
        return found
    return download(MODEL_REPO, MODEL_REVISION, MODEL_FILE, "--checkpoint")
