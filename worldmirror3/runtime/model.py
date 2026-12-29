"""Strict local checkpoint loading for the fixed WorldMirror3 architecture."""
from pathlib import Path
import torch
import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'configs/model.yaml'


def load_model(checkpoint, device):
    """Build WorldMirror3 from the fixed config and load a .ckpt or .safetensors checkpoint."""
    from worldmirror3.models.worldmirror import WorldMirror
    path = Path(checkpoint).expanduser().absolute()
    if not path.is_file():
        raise FileNotFoundError(f'Model weights not found: {path}; provide --checkpoint')
    config = yaml.safe_load(DEFAULT_CONFIG.read_text())['model']
    model = WorldMirror(**config)
    # Hub snapshot filenames carry the format; the resolved blob is just a hash.
    if path.suffix.lower() == '.safetensors' or path.resolve().suffix.lower() == '.safetensors':
        from safetensors.torch import load_file
        state = load_file(str(path), device='cpu')
    else:
        data = torch.load(str(path), map_location='cpu', weights_only=True, mmap=True)
        state = data.get('state_dict', data)
        del data
    if any(k.startswith('model.') for k in state):
        state = {k[6:]: v for k, v in state.items() if k.startswith('model.')}
    expected = model.state_dict()
    missing = [k for k in expected if k not in state]
    mismatch = [k for k in expected if k in state and expected[k].shape != state[k].shape]
    if missing or mismatch:
        raise ValueError(
            f'Checkpoint is incompatible: missing={missing[:8]}, shape_mismatch={mismatch[:8]}')
    unused = sorted(set(state) - set(expected))
    if unused:
        print(f'[Model] Ignoring {len(unused)} checkpoint-only entries')
    model.load_state_dict({k: state[k] for k in expected}, strict=True)
    del state, expected
    torch.nn.Module.to(model, device)
    model.eval()
    model.requires_grad_(False)
    print(f'[Model] Loaded {path.name} on {device}')
    return model
