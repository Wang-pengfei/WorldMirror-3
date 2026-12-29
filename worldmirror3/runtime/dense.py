"""WorldMirror 3 adapter for the shared Dense protocol."""
import hashlib


class DensePipeline:
    recipes = ("direct", "vo")

    def __init__(self, checkpoint, device):
        import torch
        from worldmirror3.runtime.model import load_model
        from worldmirror3.runtime.weights import resolve_checkpoint

        path = resolve_checkpoint(checkpoint)
        self.device = torch.device(device)
        with open(path, "rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        self.model = load_model(path, self.device)
        from wm_common.acceleration import current
        self.metadata = {"model": "worldmirror3", "checkpoint_sha256": digest,
                         "backends": {"backend": current(self.device, "worldmirror3").backend}}

    def __call__(self, images, *, mode, diagnostics):
        from worldmirror3.runtime.config import InferenceConfig
        from worldmirror3.runtime.inference import predict_tensor

        if mode not in self.recipes:
            raise ValueError(f"Unknown WorldMirror 3 recipe: {mode}")
        config = InferenceConfig(align=mode == "vo")
        predictions, _, _ = predict_tensor(self.model, images[None], config, self.device, diagnostics)
        return predictions
