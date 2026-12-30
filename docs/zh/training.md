# 训练与续训

[首页](../../README_zh.md) · [文档](../README_zh.md) · [English](../en/training.md)

## 单卡跑通第一个样例

完成[快速开始](../../README_zh.md#quick-start)后，在仓库根目录运行以下命令。切换到 Delta3R 只需改为 `MODEL=delta3r`，两款模型共用同一份数据。

```bash
python -m pip install -e ".[train]"
python -m wm_common.datasets prepare runs/tartan --tartanair
MODEL=worldmirror3
python -m wm_common.train --config-name train_tartanair model=$MODEL
```

只需准备一次数据。命令会自动下载约 230 MB 的 TartanAir V1 和 V2 样例。每条轨迹的前 64 帧用于训练，随后 64 帧用于验证。训练 60 步后，运行下方命令，对比公开权重和本次训练结果。

```bash
python -m scripts.tartanair_eval --model "$MODEL" --weights hf "runs/tartan/$MODEL/checkpoints/step=60.ckpt"
```

[验证其他轨迹](#tartanair-val) · [使用自己的 H5](#custom-data) · [四卡训练](#four-gpus) · [CPU 自检](#cpu)

<a id="resume"></a>

## 从第 60 步续训

在同一终端执行下方命令，继续训练到**总计 200 步**。续训会恢复模型、优化器、学习率计划和采样位置。请沿用原采样计划和并行布局。

```bash
python -m wm_common.train --config-name train_tartanair model=$MODEL \
  train.resume="runs/tartan/$MODEL/checkpoints/last.ckpt" trainer.max_steps=200 train.save_every_n_steps=200
```

只想加载权重重新训练时，设置 `train.pretrained=/path/to/weights.pt` 并指定新的 `output_dir`。Delta3R 推理可用 `python -m delta3r.pipeline` 的 `--custom-checkpoint` 指定权重。

<a id="custom-data"></a>

## 使用自己的 H5 训练

先[转换一个场景](datasets.md#convert)，或[使用已有 H5](datasets.md#existing-h5)。把各数据源的子目录放在 `data/packed` 下。以下命令会生成新计划并启动单卡训练。

```bash
python -m wm_common.datasets prepare runs/custom --data-root data/packed --replicas 1 --plan-steps 200
python -m wm_common.train model=worldmirror3 data.packed_run=runs/custom \
  trainer.max_steps=200 scheduler.max_steps=200 train.save_every_n_steps=200
```

`--plan-steps` 决定采样批次数，`trainer.max_steps` 决定优化器更新次数，`scheduler.max_steps` 决定学习率计划长度。示例每批更新一次。请保留原数据文件，变更数据或帧顺序时另建计划。

<a id="four-gpus"></a>

## 扩展到四卡

这个例子复用 TartanAir 计划。数据副本数等于总卡数除以序列并行度和上下文并行度的乘积。这里 `4 / (2 × 2) = 1`，仍为一个副本。副本数变化时，用对应的 `--replicas` 重新生成计划。

```bash
torchrun --standalone --nproc-per-node=4 --module wm_common.train --config-name train_tartanair \
  model=delta3r trainer.devices=4 strategy.type=fsdp parallel.sp_size=2 parallel.cp_size=2 output_dir=runs/fsdp
```

需要复现时，从第一步开始设置 `trainer.deterministic=true`，并保持硬件、软件和并行布局一致。确定性计算可能增加耗时和显存。

<a id="mixtures"></a>

## 多数据集训练参考

**验证范围**　我们使用部分样例和已有 H5 进行了测试，尚未逐个数据集从头下载、转换并完成训练验证。建议先为每个数据源[检查一个场景](datasets.md#convert)，再扩大规模。

| 配置 | 数据 | 采样方式 |
|---|---|---|
| [WorldMirror 3](../../wm_common/configs/data/multiview.yaml) | 50 个原生数据源，需配套元数据和共视文件 | 在线采样，每组 24–64 视图，全视图归一化 |
| [Delta3R](../../wm_common/configs/data/temporal.yaml) | 42 个有序数据源 | 按计划取 64–320 帧，前 8 帧归一化 |

<details>
<summary>WorldMirror 3 · 原生多视图 H5</summary>

按本地目录调整 [paths.yaml](../../wm_common/configs/paths.yaml)。示例只选 TartanAir 两个版本，备齐全部数据后可去掉 `data.include`。

```bash
DATA_ROOT="$PWD/data/native" python -m wm_common.train --config-name train_multiview 'data.include=[tartanair]'
```

默认使用八卡，更新 50,000 步，每个副本的批次上限为 50,000 个 token。恢复已有 `train_h5` 检查点时，请沿用[该配置](../../wm_common/configs/train_h5.yaml)和原并行布局。从完整检查点恢复会沿用原批次顺序。仅加载权重开始新训练时使用更新后的采样顺序。

</details>

<details>
<summary>Delta3R · 时序 H5</summary>

完整配方要求所有目录齐备。只用部分数据时，复制 [temporal.yaml](../../wm_common/configs/data/temporal.yaml)，在 `data.datasets` 中仅保留已有数据源，把 `--recipe temporal` 换成 `--config my.yaml`。

```bash
python -m wm_common.datasets prepare runs/video --recipe temporal --data-root data/packed
python -m wm_common.train --config-name train_temporal
```

默认计划为两个副本准备 107,500 批数据，训练更新 100,000 步。显存有限时，可在 `data.sampler` 下设置 `frames: [64, 64]`、`pixels: [131072, 131072]` 和 `max_batch_frames: 64`。

</details>

<a id="cpu"></a>

## 在 CPU 上试跑 WM3

使用小模型和合成数据在 CPU 上训练两步，无需下载数据或权重。

```bash
python -m wm_common.train --config-name train_smoke trainer.accelerator=cpu \
  model.embed_dim=64 model.num_heads=4 'model.serial_patch_size=[37,23]'
```

<a id="tartanair-val"></a>

## 验证新轨迹上的效果

首页使用 P000 的后续帧验证。若想测试新轨迹，请下载 V1 和 V2 同一场景下的 P001、P002，解压到 P000 同级目录，并将这四条轨迹留在训练计划之外。

<details>
<summary>每条轨迹转换 64 帧并对比检查点</summary>

```bash
mkdir -p runs/tartan/val/{v1,v2}
for seq in P001 P002; do
  python -m wm_common.datasets convert tartanair "runs/tartan/raw/abandonedfactory/Easy/$seq" \
    "runs/tartan/val/v1/$seq.h5" --limit 64
  python -m wm_common.datasets convert tartanair_v2 "runs/tartan/raw/AbandonedCable/Data_easy/$seq" \
    "runs/tartan/val/v2/$seq.h5" --camera lcam_front --limit 64
done
```

按模型选择一条命令。`--weights` 指定要对比的公开权重（`hf`）和第 60 步检查点。`mean` 是四条轨迹的等权平均。

```bash
python -m scripts.tartanair_eval --model worldmirror3 \
  --weights hf runs/tartan/worldmirror3/checkpoints/step=60.ckpt \
  --v1 runs/tartan/val/v1/{P001,P002}.h5 --v2 runs/tartan/val/v2/{P001,P002}.h5
```

```bash
python -m scripts.tartanair_eval --model delta3r \
  --weights hf runs/tartan/delta3r/checkpoints/step=60.ckpt \
  --v1 runs/tartan/val/v1/{P001,P002}.h5 --v2 runs/tartan/val/v2/{P001,P002}.h5
```

下表来自另行训练到 100 步和 200 步的实验。在这四条轨迹上，公开权重（第 0 步）的误差最低。

| 模型 | 步数 | AbsRel ↓ | 旋转误差 (°) ↓ |
|---|---:|---:|---:|
| WorldMirror 3 | 0 | 0.0577 | 0.711 |
| WorldMirror 3 | 100 | 0.0718 | 0.831 |
| WorldMirror 3 | 200 | 0.0732 | 0.796 |
| Delta3R | 0 | 0.0678 | 1.035 |
| Delta3R | 200 | 0.0910 | 1.427 |

</details>
