<p align="center"><img src="assets/brand/hero-zh.svg" width="100%" align="middle" alt="WorldMirror 3.0 · 大规模、高精度三维重建"></p>

<p align="center"><img src="assets/brand/institutions.png" width="600" align="middle" alt="腾讯混元、中国科学院自动化研究所、香港理工大学、北京大学"></p>

<div align="center">
<table>
  <tr>
    <td width="800" align="center">
      <a href="https://wang-pengfei.github.io/WorldMirror3_page/"><img src="assets/brand/worldmirror3-title.svg" width="184" align="middle" alt="WorldMirror 3"></a><br>
      无序照片输入<br>
      <a href="https://wang-pengfei.github.io/WorldMirror3_page/"><img src="assets/buttons/project.svg" alt="项目页" align="middle"></a> <a href="https://arxiv.org/abs/2612.30758"><img src="assets/buttons/paper.svg" alt="论文" align="middle"></a> <a href="https://huggingface.co/wangpengfeiatpolyu/WorldMirror-3"><img src="assets/buttons/model.svg" alt="权重" align="middle"></a>
    </td>
    <td width="800" align="center">
      <a href="https://dekuliutesla.github.io/delta3r.github.io/"><img src="assets/brand/delta3r-title.svg" width="184" align="middle" alt="Delta3R"></a><br>
      流式视频输入<br>
      <a href="https://dekuliutesla.github.io/delta3r.github.io/"><img src="assets/buttons/project.svg" alt="项目页" align="middle"></a> <a href="https://arxiv.org/abs/2612.31363"><img src="assets/buttons/paper.svg" alt="论文" align="middle"></a> <a href="https://huggingface.co/TeslaYang123/Delta3R"><img src="assets/buttons/model.svg" alt="权重" align="middle"></a>
    </td>
  </tr>
</table>
</div>

<p align="center"><img src="assets/teaser.webp" width="100%" align="middle" alt="Delta3R 三维重建演示，涵盖室外到室内穿行、长程路线、跨楼层穿行和合成街景"></p>

<p align="center"><a href="#quick-start">快速开始</a> &nbsp;·&nbsp; <a href="#interactive-demo">交互式演示</a> &nbsp;·&nbsp; <a href="docs/README_zh.md">文档</a> &nbsp;·&nbsp; <a href="README.md">English</a></p>

<a id="repository-layout"></a>

## 📢 最新动态

- **2026-12-29** · [WorldMirror 3](https://huggingface.co/wangpengfeiatpolyu/WorldMirror-3) 和 [Delta3R](https://huggingface.co/TeslaYang123/Delta3R) 的代码与模型权重已开源。Delta3R 使用 WorldMirror 3 的权重初始化训练。
- **2026-12-18** · [WorldMirror 3](https://arxiv.org/abs/2612.30758) 和 [Delta3R](https://arxiv.org/abs/2612.31363) 的技术报告已在 arXiv 发布。

## ✨ 项目亮点

- **双模型轻松切换** · 训练、评测、推理和演示时，只需修改命令中的一个参数，即可在 `worldmirror3` 和 `delta3r` 之间切换。
- **[超长序列 VO](docs/zh/evaluation.md#shared-dense)** · 两个模型都支持回环检测与重叠窗口优化，同步校正相机轨迹漂移和深度尺度。
- **训练流程开源** · 公开支持 FSDP、CP 和 SP 的[长序列训练代码](docs/zh/training.md#four-gpus)，以及覆盖 [42 个数据源的预处理工具和数据加载器](docs/zh/datasets.md#inputs-by-source)，供参考。
- **[可定制采样器](wm_common/configs/data/temporal.yaml)** · 按指定的数据集权重生成采样计划，均匀采样不同长度的序列，并将每个数据集的样本均匀分布到整个训练过程中。

如果这个项目对你有帮助，欢迎点亮一颗 ⭐ **Star**。我们会很开心！

## 🌟 概览

<table>
  <tr>
    <td width="50%" align="center"><span class="model-heading"><span class="method"><img src="assets/brand/worldmirror3.svg" width="26" height="26" align="absmiddle" alt=""> <strong>双向建模</strong></span> <span>(WorldMirror&nbsp;3)</span></span></td>
    <td width="50%" align="center"><span class="model-heading"><span class="method"><img src="assets/brand/delta3r.svg" width="26" height="26" align="absmiddle" alt=""> <strong>自回归建模</strong></span> <span>(Delta3R)</span></span></td>
  </tr>
  <tr>
    <td align="center"><strong>无序多视图输入</strong></td>
    <td align="center"><strong>流式视频输入</strong></td>
  </tr>
  <tr>
    <td align="center" valign="middle"><a href="https://wang-pengfei.github.io/WorldMirror3_page/#architecture"><img src="assets/worldmirror3.svg" width="100%" alt="跨视角推理" title="前往项目主页查看完整架构"></a></td>
    <td align="center" valign="middle"><a href="https://dekuliutesla.github.io/delta3r.github.io/#architecture"><img src="assets/delta3r.svg" width="100%" alt="因果记忆更新" title="前往项目主页查看完整架构"></a></td>
  </tr>
  <tr>
    <td valign="top">WorldMirror 3 根据初步估计的相机参数和深度，在不同视角中找到三维空间里彼此相邻的图像块，从而通过一次前向推理重建大规模场景。</td>
    <td valign="top">Delta3R 将每个新帧与近期视图和初始锚帧匹配，逐帧更新固定大小的记忆，保留局部窗口之外的几何信息。</td>
  </tr>
  <tr><td align="center" valign="top"><strong>WorldMirror 3</strong><br><a href="https://wang-pengfei.github.io/WorldMirror3_page/#results"><img width="100%" src="assets/worldmirror3-radar.svg" alt="WorldMirror 3 六维评测结果"></a></td><td align="center" valign="top"><strong>Delta3R · Direct</strong><br><a href="https://dekuliutesla.github.io/delta3r.github.io/#results"><img width="100%" src="assets/delta3r-radar.svg" alt="Delta3R 六维评测结果"></a></td></tr></table>

<p align="center"><sub>各轴从中心向外延伸，越靠外表示表现越好。未闭合的折线表示仅有部分结果。两张图采用各自的评测指标。</sub></p>

<a id="performance"></a>

<details>
<summary><strong>📊 性能表</strong></summary>

**[WorldMirror 3](https://huggingface.co/wangpengfeiatpolyu/WorldMirror-3/blob/b74bbf7a835b70f58b1a5287170463f69bd1c26b/model.safetensors)** · 稠密重建、1,000 帧耗时与零样本 360° 重建

| 方法 | AUC@30° ↑ | AbsRel ↓ | F-score ↑ | 千帧耗时（秒） ↓ | 360° AbsRel ↓ | 360° Overall ↓ |
|---|---:|---:|---:|---:|---:|---:|
| VGGT-Ω | 0.679 | 0.084 | 0.561 | 583.2 | 0.0893 | 1.5149 |
| FastVGGT | 0.588 | 0.120 | 0.479 | 341.1 | — | — |
| π³ | 0.524 | 0.109 | 0.332 | 893.2 | — | — |
| WorldMirror 2.0 | OOM | OOM | OOM | OOM | 0.0711 | 1.8105 |
| DA3-Giant | OOM | OOM | OOM | OOM | 0.1044 | 2.8318 |
| **WorldMirror 3** | **0.757** | **0.072** | **0.724** | **238.7** | **0.0447** | **0.4514** |

**[Delta3R](https://huggingface.co/TeslaYang123/Delta3R/blob/aecfa713ec6a3b72de876486ab6862c2661fcf8e/model.safetensors)** · SpatialBench Dense 和 Oxford Spires 共 119 个场景、66,415 帧。KV 和 VO（重叠窗口与回环）使用同一份公开权重。

| 方法 | AUC@30° ↑ | 归一化 ATE ↓ | δ₁.₂₅ ↑ | AbsRel ↓ | F-score ↑ | Chamfer 距离 ↓ |
|---|---:|---:|---:|---:|---:|---:|
| LingBot-Map | 0.6368 | 0.1807 | 0.8144 | 0.1815 | 0.5052 | 0.1207 |
| HorizonStream | 0.4526 | 0.2987 | 0.7342 | 0.2728 | 0.2265 | 0.2068 |
| ABot-Recon | 0.4517 | 0.3386 | 0.7850 | 0.1812 | 0.3992 | 0.2126 |
| **Delta3R · KV** | 0.6802 | 0.1695 | **0.9128** | **0.1196** | 0.5136 | **0.1115** |
| **Delta3R · VO** | **0.7237** | **0.1295** | 0.9074 | 0.1631 | **0.5352** | 0.1168 |

[横向对比两个模型](docs/zh/evaluation.md#shared-dense)时，使用相同的 109 个 Dense 场景。OOM 表示显存不足，横线表示未报告该项结果。粗体标出每列最优值。

</details>

<a id="quick-start"></a>
<a id="1-install"></a>
<a id="2-add-the-weights"></a>

## 🚀 快速开始

两个模型使用相同的输入输出参数和结果格式。

### 安装环境（Linux）

请在配备 NVIDIA CUDA 显卡的机器上，从仓库根目录运行以下命令。Delta3R 需要 SM80 及以上架构，非 Hopper 设备为试验性支持。

```bash
conda create -n worldmirror3 python=3.11 pip -y
conda activate worldmirror3
python -m pip install -r requirements/torch.txt
python -m pip install -e .
```

默认安装包含两个模型的网页演示。

<a id="hopper-acceleration"></a>
<details>
<summary><strong>⚡ 可选的 Hopper 加速（H100、H200、H20）</strong></summary>

两个模型在训练和推理时都会自动选择可用的加速后端。Hopper 用户可选装以下加速算子。

```bash
python scripts/install_native.py
```

[兼容性和故障排查](docs/zh/installation.md#choose-a-backend)

若安装预编译算子时提示缺少 `GLIBCXX_3.4.32`，请参阅 [Linux 运行库说明](docs/zh/installation.md#linux-runtime-libraries)。

</details>

### 重建场景

选择下方一个模型，每次运行用 `--output` 指定新目录。首次运行自动下载权重，无需登录。如已有本地公开权重，在命令末尾加 `--checkpoint /path/to/model.safetensors`。

**WorldMirror 3** · 试用 [Valley](examples/realistic/Valley) 的 11 张图片，也可以换成自己的无序照片目录或视频。

```bash
python -m worldmirror3.pipeline \
  --input examples/realistic/Valley \
  --output outputs/wm3
```

**Delta3R** · 试用 [Oxford Courtyard](examples/videos/O02_oxford_courtyard.mp4) 完整视频，也可以换成按播放顺序命名的图片目录。

```bash
python -m delta3r.pipeline \
  --input examples/videos/O02_oxford_courtyard.mp4 \
  --output outputs/delta3r
```

### 重建结果文件

两个模型默认保存点云 `pointcloud.ply`、相机参数 `cameras.npz`、逐帧预测 `frames/` 和轨迹图 `visualization/trajectory.svg`。[用 Python 读取结果](docs/README_zh.md#read-results)。

如需同时导出 `visualization/reconstruction.glb`，先执行 `python -m pip install -e ".[glb]"`，再给重建命令加上 `--export-format frames ply svg glb`。

<a id="interactive-demo"></a>

## 🖥️ 交互式演示

[安装](#quick-start)后，在仓库根目录任选一条命令启动演示。打开对应链接，选择示例或上传图片、视频，点击 **Run reconstruction**。

<table>
  <tr>
    <td align="left"><strong>模型</strong></td>
    <td width="44%" align="center"><strong>WorldMirror 3</strong></td>
    <td width="44%" align="center"><strong>Delta3R</strong></td>
  </tr>
  <tr>
    <td align="left"><strong>启动命令</strong></td>
    <td align="center"><code>python -m worldmirror3.demo</code></td>
    <td align="center"><code>python -m delta3r.demo</code></td>
  </tr>
  <tr>
    <td align="left"><strong>访问地址</strong></td>
    <td align="center"><a href="http://127.0.0.1:8080">localhost:8080</a></td>
    <td align="center"><a href="http://127.0.0.1:8081">localhost:8081</a></td>
  </tr>
  <tr>
    <td align="left"><strong>演示效果</strong></td>
    <td align="center"><a href="assets/worldmirror3-viewer.png"><img src="assets/worldmirror3-viewer.png" width="100%" alt="Room Cat · 8 张图片"></a><br>Room Cat · 8 张图片</td>
    <td align="center"><a href="assets/delta3r-viewer.png"><img src="assets/delta3r-viewer.png" width="100%" alt="Oxford Courtyard · 319 帧"></a><br>Oxford Courtyard · 319 帧</td>
  </tr>
</table>

WorldMirror 3 网页仅支持直推，一次处理所有采样帧。显存不足时，请降低采样率、最大帧数或分辨率。

---

<a id="training"></a>

## 🏋️ 训练

在[快速开始](#quick-start)环境中运行以下命令，自动下载并准备约 230 MB 的 TartanAir [V1](https://huggingface.co/datasets/theairlabcmu/tartanair/tree/main/abandonedfactory/Easy) 和 [V2](https://huggingface.co/datasets/theairlabcmu/tartanair2/tree/main/AbandonedCable/Data_easy) 样本。

```bash
python -m pip install -e ".[train]"
python -m wm_common.datasets prepare runs/tartan --tartanair
```

任选一个模型，单卡训练 **60 步**，每版各 30 步。每条轨迹用前 64 帧训练，后 64 帧验证。

**WorldMirror 3**

```bash
python -m wm_common.train --config-name train_tartanair model=worldmirror3
```

**Delta3R**

```bash
python -m wm_common.train --config-name train_tartanair model=delta3r
```

**实测结果**（单张 H20）

| 模型 | 总体 Loss ↓ | AUC@5 ↑ | ATE (m) ↓ | AbsRel ↓ |
|---|---|---|---|---|
| WorldMirror 3 | -0.045 → -0.370 | 77.30% → 78.12% | 0.05308 → 0.04914 | 0.05603 → 0.05577 |
| Delta3R | 0.907 → 0.291 | 60.66% → 63.17% | 0.09471 → 0.09095 | 0.06498 → 0.06253 |

总体 Loss 比较前后各 20 步的均值。其余指标比较训练前后两段验证片段的均值。

<details>
<summary>复现实测结果</summary>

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

[训练配置、续训与多卡训练](docs/zh/training.md)

---

<a id="evaluation"></a>

## 📐 评测

复现[首页指标](#performance)时，按下方模型选择命令。横向比较两个模型时，请用[相同的 109 个 Dense 场景做 VO 对比](docs/zh/evaluation.md#shared-dense)。

在[快速开始](#quick-start)环境中安装评测依赖，并[下载和检查 SpatialBench Dense](docs/zh/evaluation-data.md#spatialbench-dense)。将下方路径改为解压目录。

```bash
python -m pip install -e ".[eval]"
export SPATIALBENCH_ROOT=/data/SpatialBenchmark
```

### WorldMirror 3 · Dense

按 [WM3 论文评测流程](docs/zh/evaluation.md#paper-protocol)评测 109 个场景。

```bash
python -m wm_common.spatialbench --model worldmirror3 --root "$SPATIALBENCH_ROOT" \
  --density dense --output outputs/wm3_dense
```

在 `spatialbench_summary.json` 中查看 AUC@30°、AbsRel 和 F-score。

### Delta3R · Dense + Oxford Spires

除 Dense 外，还需准备 [10 条 Oxford 序列](docs/zh/evaluation-data.md#oxford-spires)。将 `OXFORD_ROOT` 指向预处理后的目录，再选择一种模式。

```bash
export OXFORD_ROOT=/data/oxford_spires_processed
```

**KV** · 逐帧流式重建。

```bash
python -m wm_common.evaluate --model delta3r --spatialbench "$SPATIALBENCH_ROOT" --oxford "$OXFORD_ROOT" \
  --recipe kv --output outputs/delta3r_kv
```

**VO** · 对齐重叠窗口并检测回环。

```bash
python -m wm_common.evaluate --model delta3r --spatialbench "$SPATIALBENCH_ROOT" --oxford "$OXFORD_ROOT" \
  --recipe vo --output outputs/delta3r_vo
```

在 `spatialbench_summary.csv` 中找到 `SCENE_WEIGHTED_MEAN` 行，对照 [119 个场景的参考指标](docs/zh/evaluation.md#reference-results)。

[评测 Medium 和 Sparse](docs/zh/evaluation.md#medium-and-sparse) · [排查 Open3D 运行库问题](docs/zh/installation.md#linux-runtime-libraries)

---

<a id="引用"></a>

## 📖 引用

如果你的研究使用了 WorldMirror 3 或 Delta3R，请引用相应的论文。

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

<a id="许可"></a>

## 📄 许可

本项目采用 [Apache License 2.0](LICENSE) 发布。

## 🙏 致谢

感谢 [HunyuanWorld 1.0](https://github.com/Tencent-Hunyuan/HunyuanWorld-1.0)、[HY-World 2.0](https://github.com/Tencent-Hunyuan/HY-World-2.0)、[HY-World 3.0](https://3d-models.hunyuan.tencent.com/world/) 和 [WorldMirror](https://github.com/Tencent-Hunyuan/HunyuanWorld-Mirror) 团队在三维世界生成与重建方面的工作。

感谢 [VGGT](https://github.com/facebookresearch/vggt)、[VGGT-Ω](https://github.com/facebookresearch/vggt-omega) 和 [DINOv3](https://github.com/facebookresearch/dinov3) 的作者分享研究成果与代码。我们的尺度归一化（scale-norm）方法和 Oxford Spires 数据预处理脚本均改编自 [LingBot-Map](https://github.com/Robbyant/LingBot-Map)。损失函数的设计受到 [ABot-Recon](https://github.com/amap-cvlab/ABot-Recon) 的启发。
