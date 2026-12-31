<p align="center"><img src="assets/brand/hero-en.svg" width="100%" align="middle" alt="WorldMirror 3.0 · Scalable and accurate 3D reconstruction"></p>

<p align="center"><img src="assets/brand/institutions.png" width="600" align="middle" alt="Tencent Hunyuan, Institute of Automation, Chinese Academy of Sciences, The Hong Kong Polytechnic University, Peking University"></p>

<div align="center">
<table>
  <tr>
    <td width="800" align="center">
      <a href="https://wang-pengfei.github.io/WorldMirror3_page/"><img src="assets/brand/worldmirror3-title.svg" width="184" align="middle" alt="WorldMirror 3"></a><br>
      Unordered photo input<br>
      <a href="https://wang-pengfei.github.io/WorldMirror3_page/"><img src="assets/buttons/project.svg" alt="Project" align="middle"></a> <a href="https://arxiv.org/abs/2612.30758"><img src="assets/buttons/paper.svg" alt="Paper" align="middle"></a> <a href="https://huggingface.co/wangpengfeiatpolyu/WorldMirror-3"><img src="assets/buttons/model.svg" alt="Weights" align="middle"></a>
    </td>
    <td width="800" align="center">
      <a href="https://dekuliutesla.github.io/delta3r.github.io/"><img src="assets/brand/delta3r-title.svg" width="184" align="middle" alt="Delta3R"></a><br>
      Streaming video input<br>
      <a href="https://dekuliutesla.github.io/delta3r.github.io/"><img src="assets/buttons/project.svg" alt="Project" align="middle"></a> <a href="https://arxiv.org/abs/2612.31363"><img src="assets/buttons/paper.svg" alt="Paper" align="middle"></a> <a href="https://huggingface.co/TeslaYang123/Delta3R"><img src="assets/buttons/model.svg" alt="Weights" align="middle"></a>
    </td>
  </tr>
</table>
</div>

<p align="center"><img src="assets/teaser.webp" width="100%" align="middle" alt="Delta3R reconstructs an outdoor-to-indoor path, a long route, a multi-story building and a synthetic street scene"></p>

<p align="center"><a href="#quick-start">Quick start</a> &nbsp;·&nbsp; <a href="#interactive-demo">Interactive Demo</a> &nbsp;·&nbsp; <a href="docs/README.md">Docs</a> &nbsp;·&nbsp; <a href="README_zh.md">简体中文</a></p>

<a id="repository-layout"></a>

## 📢 News

- **2026-12-29** · The code and model weights for [WorldMirror 3](https://huggingface.co/wangpengfeiatpolyu/WorldMirror-3) and [Delta3R](https://huggingface.co/TeslaYang123/Delta3R) trained from the former's checkpoint were released.
- **2026-12-18** · The technical reports for [WorldMirror 3](https://arxiv.org/abs/2612.30758) and [Delta3R](https://arxiv.org/abs/2612.31363) appeared on arXiv.

## ✨ Features

- **Easy model switching.** Change one argument to swap `worldmirror3` and `delta3r` for training, evaluation, inference and demos.
- **[VO for extremely long sequences](docs/en/evaluation.md#shared-dense).** Both models support loop closures and optimize overlapping windows to correct camera drift and depth scale together.
- **Open training pipeline.** We release [long-sequence training code](docs/en/training.md#four-gpus) using FSDP/CP/SP and [preprocessing tools and dataloaders for 42 data sources](docs/en/datasets.md#inputs-by-source) for reference.
- **[Customizable sampler](wm_common/configs/data/temporal.yaml).** Generate sampling plans that match dataset weights, sample sequence lengths uniformly, and distribute samples from each dataset evenly throughout training.

If you find this repository useful, please give us a ⭐ **Star**. It makes our day!

## 🌟 Overview

<table>
  <tr>
    <td width="50%" align="center"><span class="model-heading"><span class="method"><img src="assets/brand/worldmirror3.svg" width="26" height="26" align="absmiddle" alt=""> <strong>Bidirectional</strong></span> <span>(WorldMirror&nbsp;3)</span></span></td>
    <td width="50%" align="center"><span class="model-heading"><span class="method"><img src="assets/brand/delta3r.svg" width="26" height="26" align="absmiddle" alt=""> <strong>AutoRegressive</strong></span> <span>(Delta3R)</span></span></td>
  </tr>
  <tr>
    <td align="center"><strong>Unordered Multi-view Input</strong></td>
    <td align="center"><strong>Streaming Video Input</strong></td>
  </tr>
  <tr>
    <td align="center" valign="middle"><a href="https://wang-pengfei.github.io/WorldMirror3_page/#architecture"><img src="assets/worldmirror3.svg" width="100%" alt="Cross-view reasoning" title="View the full architecture on the project page"></a></td>
    <td align="center" valign="middle"><a href="https://dekuliutesla.github.io/delta3r.github.io/#architecture"><img src="assets/delta3r.svg" width="100%" alt="Causal memory update" title="View the full architecture on the project page"></a></td>
  </tr>
  <tr>
    <td valign="top">WorldMirror 3 uses early camera and depth estimates to find patches that are close in 3D across views. This lets the model reconstruct large scenes in a single forward pass.</td>
    <td valign="top">Delta3R matches each new frame to recent views and initial anchors. It updates a fixed-size memory once per frame to retain geometric cues beyond the local window.</td>
  </tr>
  <tr><td align="center" valign="top"><strong>WorldMirror 3</strong><br><a href="https://wang-pengfei.github.io/WorldMirror3_page/#results"><img width="100%" src="assets/worldmirror3-radar.svg" alt="WorldMirror 3 six-axis benchmark"></a></td><td align="center" valign="top"><strong>Delta3R · Direct</strong><br><a href="https://dekuliutesla.github.io/delta3r.github.io/#results"><img width="100%" src="assets/delta3r-radar.svg" alt="Delta3R six-axis benchmark"></a></td></tr></table>

<p align="center"><sub>Ranges run from center to edge. Farther out is better. Open lines show partial results. Each chart uses its own metrics.</sub></p>

<a id="performance"></a>

<details>
<summary><strong>📊 Performance tables</strong></summary>

**[WorldMirror 3](https://huggingface.co/wangpengfeiatpolyu/WorldMirror-3/blob/b74bbf7a835b70f58b1a5287170463f69bd1c26b/model.safetensors)** · Dense reconstruction, runtime for 1,000 frames and zero-shot 360° reconstruction

| Method | AUC@30° ↑ | AbsRel ↓ | F-score ↑ | 1K time (s) ↓ | 360° AbsRel ↓ | 360° Overall ↓ |
|---|---:|---:|---:|---:|---:|---:|
| VGGT-Ω | 0.679 | 0.084 | 0.561 | 583.2 | 0.0893 | 1.5149 |
| FastVGGT | 0.588 | 0.120 | 0.479 | 341.1 | — | — |
| π³ | 0.524 | 0.109 | 0.332 | 893.2 | — | — |
| WorldMirror 2.0 | OOM | OOM | OOM | OOM | 0.0711 | 1.8105 |
| DA3-Giant | OOM | OOM | OOM | OOM | 0.1044 | 2.8318 |
| **WorldMirror 3** | **0.757** | **0.072** | **0.724** | **238.7** | **0.0447** | **0.4514** |

**[Delta3R](https://huggingface.co/TeslaYang123/Delta3R/blob/4fb9fc2387252e6541a52515664f7f736b636fd8/model.safetensors)** · SpatialBench Dense and Oxford Spires cover 119 scenes and 66,415 frames. KV and VO (overlapping windows with loop closure) use the same public weights.

| Method | AUC@30° ↑ | ATE<sub>Norm</sub> ↓ | δ₁.₂₅ ↑ | AbsRel ↓ | F-score ↑ | Chamfer distance ↓ |
|---|---:|---:|---:|---:|---:|---:|
| LingBot-Map | 0.6368 | 0.1807 | 0.8144 | 0.1815 | 0.5052 | 0.1207 |
| HorizonStream | 0.4526 | 0.2987 | 0.7342 | 0.2728 | 0.2265 | 0.2068 |
| ABot-Recon | 0.4517 | 0.3386 | 0.7850 | 0.1812 | 0.3992 | 0.2126 |
| **Delta3R · KV** | 0.6768 | 0.1772 | 0.9133 | **0.1177** | **0.5276** | **0.1095** |
| **Delta3R · VO** | **0.7302** | **0.1236** | **0.9139** | 0.1464 | 0.5221 | 0.1203 |

For a [head-to-head comparison](docs/en/evaluation.md#shared-dense), run both models on the same 109 Dense scenes. OOM means the GPU ran out of memory. A dash indicates an unavailable result. Bold marks the best value in each column shown.

</details>

<a id="quick-start"></a>
<a id="1-install"></a>
<a id="2-add-the-weights"></a>

## 🚀 Quick Start

Both models use the same command-line options for input and output and save results in a common format.

### Install on Linux

Run from the repository root on a machine with an NVIDIA CUDA GPU. Delta3R requires SM80+ and is experimental on non-Hopper GPUs.

```bash
conda create -n worldmirror3 python=3.11 pip -y
conda activate worldmirror3
python -m pip install -r requirements/torch.txt
python -m pip install -e .
```

Both browser demos are included.

<a id="hopper-acceleration"></a>
<details>
<summary><strong>⚡ Optional Hopper acceleration (H100, H200, H20)</strong></summary>

Both models select available acceleration automatically for training and inference. On Hopper, you can add the optional kernels.

```bash
python scripts/install_native.py
```

[Compatibility and troubleshooting](docs/en/installation.md#choose-a-backend)

If the installer reports `GLIBCXX_3.4.32` for the prebuilt kernels, see [Linux runtime libraries](docs/en/installation.md#linux-runtime-libraries).

</details>

### Reconstruct a scene

Choose one model below and use a new `--output` directory for each run. Weights download automatically on first use without login. To use local release weights, append `--checkpoint /path/to/model.safetensors`.

**WorldMirror 3** · Try the 11 [Valley](examples/realistic/Valley) images. You can also use your own unordered photos or a video.

```bash
python -m worldmirror3.pipeline \
  --input examples/realistic/Valley \
  --output outputs/wm3
```

**Delta3R** · Reconstruct the full [Oxford Courtyard](examples/videos/O02_oxford_courtyard.mp4) video. You can also use a folder of images named in playback order.

```bash
python -m delta3r.pipeline \
  --input examples/videos/O02_oxford_courtyard.mp4 \
  --output outputs/delta3r
```

### Reconstruction files

Both models save `pointcloud.ply`, `cameras.npz`, per-frame predictions in `frames/` and a camera path in `visualization/trajectory.svg`. [Read these results in Python](docs/README.md#read-results).

To also export `visualization/reconstruction.glb`, install `python -m pip install -e ".[glb]"` and add `--export-format frames ply svg glb` to your reconstruction command.

<a id="interactive-demo"></a>

## 🖥️ Interactive Demo

After [installation](#quick-start), run either command from the repository root. Open the link, choose an example or upload images or a video, then click **Run reconstruction**.

<table>
  <tr>
    <td align="left"><strong>Model</strong></td>
    <td width="44%" align="center"><strong>WorldMirror 3</strong></td>
    <td width="44%" align="center"><strong>Delta3R</strong></td>
  </tr>
  <tr>
    <td align="left"><strong>Launch</strong></td>
    <td align="center"><code>python -m worldmirror3.demo</code></td>
    <td align="center"><code>python -m delta3r.demo</code></td>
  </tr>
  <tr>
    <td align="left"><strong>Open</strong></td>
    <td align="center"><a href="http://127.0.0.1:8080">localhost:8080</a></td>
    <td align="center"><a href="http://127.0.0.1:8081">localhost:8081</a></td>
  </tr>
  <tr>
    <td align="left"><strong>Preview</strong></td>
    <td align="center"><a href="assets/worldmirror3-viewer.png"><img src="assets/worldmirror3-viewer.png" width="100%" alt="Room Cat · 8 images"></a><br>Room Cat · 8 images</td>
    <td align="center"><a href="assets/delta3r-viewer.png"><img src="assets/delta3r-viewer.png" width="100%" alt="Oxford Courtyard · 319 frames"></a><br>Oxford Courtyard · 319 frames</td>
  </tr>
</table>

The WorldMirror 3 web demo processes all sampled frames in a single pass. If GPU memory runs low, reduce the sample rate, frame limit or resolution.

---

<a id="training"></a>

## 🏋️ Training

Use the [Quick Start](#quick-start) environment to download and prepare about 230 MB of TartanAir [V1](https://huggingface.co/datasets/theairlabcmu/tartanair/tree/main/abandonedfactory/Easy) and [V2](https://huggingface.co/datasets/theairlabcmu/tartanair2/tree/main/AbandonedCable/Data_easy) samples.

```bash
python -m pip install -e ".[train]"
python -m wm_common.datasets prepare runs/tartan --tartanair
```

Choose one model and train on one GPU for **60 steps**, 30 per version. Each clip uses the first 64 frames for training and the next 64 for validation.

**WorldMirror 3**

```bash
python -m wm_common.train --config-name train_tartanair model=worldmirror3
```

**Delta3R**

```bash
python -m wm_common.train --config-name train_tartanair model=delta3r
```

**Measured results** (one H20)

| Model | Total loss ↓ | AUC@5 ↑ | ATE (m) ↓ | AbsRel ↓ |
|---|---|---|---|---|
| WorldMirror 3 | -0.045 → -0.370 | 77.30% → 78.12% | 0.05308 → 0.04914 | 0.05603 → 0.05577 |
| Delta3R | 0.676 → 0.186 | 62.09% → 64.96% | 0.08465 → 0.08089 | 0.06507 → 0.06295 |

Loss compares the first and last 20 steps by mean. Validation metrics show the two-clip average before and after training.

<details>
<summary>Reproduce the measurements</summary>

**WorldMirror 3**

```bash
python -m scripts.tartanair_losses runs/tartan runs/tartan/worldmirror3/csv/version_0/metrics.csv
python -m scripts.tartanair_eval --model worldmirror3 --weights hf runs/tartan/worldmirror3/checkpoints/step=60.ckpt
```

**Delta3R**

```bash
python -m scripts.tartanair_losses runs/tartan runs/tartan/delta3r/csv/version_0/metrics.csv
python -m scripts.tartanair_eval --model delta3r --weights hf runs/tartan/delta3r/checkpoints/step=60.ckpt
```

</details>

[Training settings, resume and multi-GPU training](docs/en/training.md)

---

<a id="evaluation"></a>

## 📐 Evaluation

To reproduce the [homepage scores](#performance), choose a model below. To compare the models directly, use [VO on the same 109 Dense scenes](docs/en/evaluation.md#shared-dense).

In the [Quick Start](#quick-start) environment, install the evaluation dependencies and [download and check SpatialBench Dense](docs/en/evaluation-data.md#spatialbench-dense). Set the path below to the extracted directory.

```bash
python -m pip install -e ".[eval]"
export SPATIALBENCH_ROOT=/data/SpatialBenchmark
```

### WorldMirror 3 · Dense

Run the [WM3 paper evaluation](docs/en/evaluation.md#paper-protocol) on 109 scenes.

```bash
python -m wm_common.spatialbench --model worldmirror3 --root "$SPATIALBENCH_ROOT" \
  --density dense --output outputs/wm3_dense
```

Read AUC@30°, AbsRel and F-score in `spatialbench_summary.json`.

### Delta3R · Dense + Oxford Spires

Prepare [10 Oxford sequences](docs/en/evaluation-data.md#oxford-spires) in addition to Dense. Set `OXFORD_ROOT` to the processed directory, then choose one mode.

```bash
export OXFORD_ROOT=/data/oxford_spires_processed
```

**KV** · Stream one frame at a time.

```bash
python -m wm_common.evaluate --model delta3r --spatialbench "$SPATIALBENCH_ROOT" --oxford "$OXFORD_ROOT" \
  --recipe kv --output outputs/delta3r_kv
```

**VO** · Align overlapping windows and detect loop closures.

```bash
python -m wm_common.evaluate --model delta3r --spatialbench "$SPATIALBENCH_ROOT" --oxford "$OXFORD_ROOT" \
  --recipe vo --output outputs/delta3r_vo
```

Compare the `SCENE_WEIGHTED_MEAN` row in `spatialbench_summary.csv` with the [119-scene reference scores](docs/en/evaluation.md#reference-results).

[Medium and Sparse](docs/en/evaluation.md#medium-and-sparse) · [Troubleshoot Open3D](docs/en/installation.md#linux-runtime-libraries)

---

<a id="citation"></a>

## 📖 Citation

If you use WorldMirror 3 or Delta3R in your research, please cite the corresponding paper.

### WorldMirror 3

```bibtex
@misc{wang2026worldmirror3scalablefeedforward,
  title={WorldMirror 3: Scalable Feed-Forward 3D Reconstruction with Geometry-Aware Sparse Attention},
  author={Pengfei Wang and Zhenwei Wang and Yijia Guo and Yang Liu and Hao Yu and Junta Wu and Penghao Zhao and Jinhao Zhang and Tengfei Wang and Lei Zhang and Chunchao Guo},
  year={2026},
  eprint={2612.30758},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.30758},
}
```

### Delta3R

```bibtex
@misc{liu2026delta3rdeltamemorystreaming,
  title={Delta3R: Delta Memory for Streaming 3D Reconstruction},
  author={Yang Liu and Zhenwei Wang and Yijia Guo and Pengfei Wang and Chenjie Cao and Junta Wu and Penghao Zhao and Jinhao Zhang and Junran Peng and Tengfei Wang and Chunchao Guo and Zhaoxiang Zhang},
  year={2026},
  eprint={2612.31363},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.31363},
}
```

<a id="license"></a>

## 📄 License

This project is released under the [Apache License 2.0](LICENSE).

## 🙏 Acknowledgements

We thank the teams behind [HunyuanWorld 1.0](https://github.com/Tencent-Hunyuan/HunyuanWorld-1.0), [HY-World 2.0](https://github.com/Tencent-Hunyuan/HY-World-2.0), [HY-World 3.0](https://3d-models.hunyuan.tencent.com/world/), and [WorldMirror](https://github.com/Tencent-Hunyuan/HunyuanWorld-Mirror) for their work on 3D world generation and reconstruction.

We also thank the authors of [VGGT](https://github.com/facebookresearch/vggt), [VGGT-Ω](https://github.com/facebookresearch/vggt-omega), and [DINOv3](https://github.com/facebookresearch/dinov3) for sharing their research and code. We adapted our scale normalization (scale-norm) and Oxford Spires preprocessing script from [LingBot-Map](https://github.com/Robbyant/LingBot-Map). [ABot-Recon](https://github.com/amap-cvlab/ABot-Recon) inspired the design of our loss functions.
