# WorldMirror 3 and Delta3R

[Home](../README.md) · [简体中文](README_zh.md)

New here? [Reconstruct a scene](../README.md#quick-start) or [open the browser demo](../README.md#interactive-demo). Run commands from the repository root.

| I want to… | Start here |
|---|---|
| Set up a GPU | [Installation](en/installation.md) · [Hopper acceleration](en/installation.md#choose-a-backend) |
| Use my reconstruction | [Read cameras and frames](#read-results) |
| Train a model | [60-step example](../README.md#training) · [Resume or use multiple GPUs](en/training.md) |
| Train on my data | [Prepare training data](en/datasets.md) · [Start training](en/training.md#custom-data) |
| Reproduce scores | [Choose the benchmark](en/evaluation.md) · [Download the required data](en/evaluation-data.md) |

<a id="read-results"></a>

## Read results in Python

Open the output directory from [Quick Start](../README.md#quick-start) without loading model weights. Use `outputs/wm3` for WorldMirror 3 or `outputs/delta3r` for Delta3R.

`scene.c2w` holds camera-to-world poses and `scene.intrinsics` holds camera intrinsics. Frame indices start at zero.

```python
from wm_common.results import Reconstruction

scene = Reconstruction("outputs/wm3")
print(len(scene), scene.c2w.shape, scene.intrinsics.shape)
first_frame = scene.frame(0)
```

For input and export options, run `python -m worldmirror3.pipeline --help` or `python -m delta3r.pipeline --help`.
