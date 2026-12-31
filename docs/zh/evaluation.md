# 评测 WorldMirror 3 与 Delta3R

[首页](../../README_zh.md) · [文档](../README_zh.md) · [English](../en/evaluation.md)

| 目标 | 所需数据 | 评测入口 |
|---|---|---|
| [复现 WorldMirror 3 首页指标](#paper-protocol) | SpatialBench Dense 的 109 个场景 | `wm_common.spatialbench` |
| [复现 Delta3R 首页 KV 或 VO 指标](#run-the-full-benchmark) | 109 个 Dense 场景和 10 条 Oxford Spires 序列 | `wm_common.evaluate` |
| [直接对比两个模型](#shared-dense) | 两个模型都用相同的 109 个 Dense 场景 | `wm_common.evaluate` |
| [评测 Medium 或 Sparse](#medium-and-sparse) | 每组 129 个场景 | `wm_common.spatialbench` |

<a id="install"></a>

## 准备环境

完成[快速开始](../../README_zh.md#quick-start)后运行 `python -m pip install -e ".[eval]"`。[准备评测数据](evaluation-data.md)，将 `/data` 换成实际路径。每次评测使用新的输出目录。

<a id="run-one-scene"></a>

<details>
<summary>可选 · 先试跑一个场景</summary>

按已下载的数据选择一条命令。两个示例都使用 Delta3R 默认的逐帧流式模式（`kv`）。

**ScanNet++ · 100 帧，含点云评测**

```bash
python -m wm_common.evaluate --model delta3r \
  --spatialbench /data/SpatialBenchmark --scene scannetpp/scannetpp_1ada7a0617_dense \
  --output outputs/scan
```

**Oxford · 319 帧，仅评测相机轨迹**

```bash
python -m wm_common.evaluate --model delta3r \
  --oxford /data/oxford_spires_processed --scene oxford_spires/christ-church-02 \
  --output outputs/oxford
```

在 `spatialbench_summary.csv` 查看均值，在 `scenes.json` 查看逐场景结果。运行 `python -m wm_common.evaluate --model delta3r --list-scenes` 查看其他场景 ID。

</details>

<a id="paper-protocol"></a>

## 复现 WorldMirror 3 的 Dense 指标

WM3 论文评测一次处理场景中的所有视角（`direct`）。这条命令对应[首页](../../README_zh.md#performance)性能表的前三列。千帧耗时和 360° 重建需单独评测。

```bash
python -m wm_common.spatialbench --model worldmirror3 --root /data/SpatialBenchmark \
  --density dense --output outputs/wm3_dense
```

打开 `outputs/wm3_dense/spatialbench_summary.json`。当 `dense.full_split` 为 `true` 时，请从 `dense.scene_weighted` 读取下表中的三项指标，与首页参考值对比。每项指标只对有该项得分的场景取平均，每个场景权重相同。

| 首页指标 | JSON 字段 | 参考值 |
|---|---|---:|
| AUC@30° ↑ | `camera/auc_30` | 0.757 |
| AbsRel ↓ | `depth/abs_rel` | 0.072 |
| F-score ↑ | `pointcloud_pred_pose/f_score` | 0.724 |

<details>
<summary>评测完整性与各项指标的场景数</summary>

- `full_split=false` 表示只跑了子集，或跳过了该分组要求的点云评测。复现完整 Dense 时，请去掉场景筛选参数和 `--skip-pointcloud`，换新目录重跑。
- `metric_counts` 记录各项均值分别来自多少个场景。KITTI Odometry 没有深度标注，F-score 也只统计有参考网格的场景。程序会自动核对关键指标的场景数。

</details>

<a id="run-the-full-benchmark"></a>

## 复现 Delta3R 的 Dense 与 Oxford 联合评测结果

按要复现的表格行选择命令。两行使用相同的权重和全部 119 个场景，通过 `--recipe` 选择重建模式。

**KV** 逐帧重建，复用前面帧缓存的注意力键和值。

```bash
python -m wm_common.evaluate --model delta3r --spatialbench /data/SpatialBenchmark --oxford /data/oxford_spires_processed \
  --recipe kv --output outputs/delta3r_kv
```

**VO** 对齐相邻窗口，并用 CLS 特征检索回环。每个窗口 64 帧，相邻窗口重叠 16 帧。

```bash
python -m wm_common.evaluate --model delta3r --spatialbench /data/SpatialBenchmark --oxford /data/oxford_spires_processed \
  --recipe vo --output outputs/delta3r_vo
```

<a id="reference-results"></a>

在输出目录的 `spatialbench_summary.csv` 中找到 `SCENE_WEIGHTED_MEAN` 行，确认 `num_scenes` 为 119。将 `ATE/RMSRadius (%)` 除以 100 得到归一化 ATE。`PC_Overall` 对应 Chamfer 距离。

| 模式 | AUC@30° ↑ | 归一化 ATE ↓ | δ < 1.25 ↑ | AbsRel ↓ | F-score ↑ | Chamfer ↓ |
|---|---:|---:|---:|---:|---:|---:|
| KV | 0.6802 | 0.1695 | 0.9128 | 0.1196 | 0.5136 | 0.1115 |
| VO | 0.7237 | 0.1295 | 0.9074 | 0.1631 | 0.5352 | 0.1168 |

上表使用 H20 [原生后端](installation.md#choose-a-backend)，共 66,415 帧。深度指标覆盖 98 个场景，点云指标覆盖 26 个场景。Oxford 只参与相机相关指标的计算。

<details>
<summary>断点续跑、双卡评测与自定义权重</summary>

- 中断后在原命令末尾加 `--resume`，保持后端、数据、权重、模式及输出目录不变。
- 双卡运行时，把 `python -m wm_common.evaluate` 换成 `torchrun --standalone --nproc-per-node=2 --module wm_common.evaluate`。
- 评测自己的权重时加 `--custom-checkpoint my_weights.pt`。

</details>

<a id="shared-dense"></a>

## 在相同的 109 个场景上对比模型

两个模型都用 `--recipe vo`，只评测 SpatialBench Dense。两者均使用 64 帧窗口、16 帧重叠，并检测回环。序列不超过 64 帧时，WM3 一次处理全部帧。

```bash
export SPATIALBENCH_ROOT=/data/SpatialBenchmark
python -m wm_common.evaluate --model worldmirror3 --spatialbench "$SPATIALBENCH_ROOT" --recipe vo --output outputs/wm3_dense_vo
python -m wm_common.evaluate --model delta3r --spatialbench "$SPATIALBENCH_ROOT" --recipe vo --output outputs/delta3r_dense_vo
```

对比两个输出目录中 `spatialbench_summary.csv` 的 `SCENE_WEIGHTED_MEAN` 行，两边都应为 `num_scenes=109`。

<details>
<summary>深度预处理与轨迹指标</summary>

- **深度** · 统一评测将 7-Scenes 的原始深度[配准到 RGB 图像](evaluation-data.md#depth-registration)。WM3 论文评测直接使用数据包中的深度图。两种处理方式可能影响参与 AbsRel 计算的像素范围。
- **轨迹** · WM3 论文评测以米为单位报告 ATE。Delta3R 表中的归一化 ATE 为 ATE 除以真实轨迹的均方根半径。

</details>

<details>
<summary>用同一份 WM3 权重比较两种对齐模式</summary>

将 `WM3_CHECKPOINT` 设为本地权重路径，`OXFORD_ROOT` 设为预处理后的 Oxford 目录。只测 Dense 时去掉 `--oxford` 和对应路径。对比工具要求权重和场景一致。

```bash
for recipe in direct vo; do
  python -m wm_common.evaluate --model worldmirror3 --recipe "$recipe" --checkpoint "$WM3_CHECKPOINT" \
    --spatialbench "$SPATIALBENCH_ROOT" --oxford "$OXFORD_ROOT" --output "outputs/$recipe"
done
python -m wm_common.compare outputs/direct outputs/vo > outputs/comparison.json
```

</details>

<a id="medium-and-sparse"></a>

## 评测 Medium 或 Sparse

两个模型均可使用 WM3 论文评测入口。打开 `spatialbench_summary.json`，确认 `medium.full_split` 或 `sparse.full_split` 为 `true`，再读取对应分组的 `scene_weighted`。

<details>
<summary>Medium 和 Sparse（各 129 个场景）</summary>

[下载对应分组](evaluation-data.md#medium-and-sparse)。设置 `split=medium` 或 `split=sparse`，检查数据后，在同一终端选择一条模型命令。

```bash
export SPATIALBENCH_ROOT=/data/SpatialBenchmark
split=medium
python -m wm_common.spatialbench --model worldmirror3 --root "$SPATIALBENCH_ROOT" --density "$split" --check-data
```

**WorldMirror 3**

```bash
python -m wm_common.spatialbench --model worldmirror3 --root "$SPATIALBENCH_ROOT" --density "$split" --output "outputs/wm3_$split"
```

**Delta3R · KV**

```bash
python -m wm_common.spatialbench --model delta3r --root "$SPATIALBENCH_ROOT" --density "$split" --recipe kv --output "outputs/delta3r_kv_$split"
```

**Delta3R · VO**

```bash
python -m wm_common.spatialbench --model delta3r --root "$SPATIALBENCH_ROOT" --density "$split" --recipe vo --output "outputs/delta3r_vo_$split"
```

试跑一个场景时加 `--dataset robolab --max-scenes 1`。两个分组均报告 AUC@30 和 AbsRel，Medium 另报告 ATE（米）和 F-score。

</details>
