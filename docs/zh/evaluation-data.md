# 准备评测数据

[首页](../../README_zh.md) · [文档](../README_zh.md) · [English](../en/evaluation-data.md)

先安装[评测依赖](evaluation.md#install)，把 `/data` 换成你的存储路径。已有数据可直接[用 CPU 检查一个场景](#check-data)。

| 目标 | 所需数据 |
|---|---|
| 试跑一条序列 | [Oxford Christ Church 02](#oxford-spires) |
| WM3 Dense 或双模型对比 | [SpatialBench Dense](#spatialbench-dense)（109 个场景） |
| Delta3R 首页指标 | [Dense](#spatialbench-dense) 和[全部 10 条 Oxford 序列](#oxford-spires) |
| Medium 或 Sparse | [下载对应分组](#medium-and-sparse) |

<a id="oxford-spires"></a>

## Oxford Spires

请用以下固定版本。[后续更新](https://huggingface.co/datasets/ori-drs/oxford_spires_dataset/commit/9eac362e9929df757eac82592fa220729f3c5354)改变了白平衡并重命名了 `christ-church-05`。以下两种下载方式任选其一。

### 1. 下载原始数据

**Christ Church 02**

```bash
hf download ori-drs/oxford_spires_dataset --repo-type dataset \
  --revision fe33451b396500770cee196f26df02bd1d3daee2 \
  --local-dir /data/oxford_spires_dataset \
  'calibration/cam0.yaml' 'calibration/cam-lidar-imu.yaml' \
  'sequences/2024-03-18-christ-church-02/raw/images.zip' \
  'sequences/2024-03-18-christ-church-02/processed/trajectory/gt-tum.txt'
```

<details>
<summary>全部 10 条序列（预处理前约 76 GB）</summary>

```bash
for seq in 2024-03-12-keble-college-{02,03,04,05} \
           2024-03-13-observatory-quarter-{01,02} \
           2024-03-18-christ-church-{02,03,05} \
           2024-05-20-bodleian-library-02
do
  hf download ori-drs/oxford_spires_dataset --repo-type dataset \
    --revision fe33451b396500770cee196f26df02bd1d3daee2 \
    --local-dir /data/oxford_spires_dataset \
    calibration/cam0.yaml calibration/cam-lidar-imu.yaml \
    "sequences/$seq/raw/images.zip" "sequences/$seq/processed/trajectory/gt-tum.txt"
done
```

</details>

### 2. 预处理序列

在本仓库根目录运行自带的 [Oxford 脚本](../../tools/oxford.py)。将 `--dataset_dir` 指向包含 `calibration/` 和 `sequences/` 的目录，无需解压 `images.zip`。下载一条或全部 10 条序列都用同一条命令。

```bash
python tools/oxford.py \
  --dataset_dir /data/oxford_spires_dataset \
  --output_dir /data/oxford_spires_processed
```

脚本在 CPU 上运行，每条序列最多处理 3,840 帧，并跳过已有输出目录的序列。评测时将 `--output_dir` 的路径传给 `--oxford`，评测器每隔 12 帧采样一次。

### 3. 检查输出

以 Christ Church 02 为例，输出目录应如下所示。运行 [CPU 检查命令](#check-data)，确认评测器读到 319 帧。

```text
/data/oxford_spires_processed/christ-church-02/
├── images/
│   ├── 000000.png
│   ├── 000001.png
│   └── …
├── poses_c2w.txt
└── intrinsics.txt
```

<a id="spatialbench-dense"></a>

## SpatialBench Dense

两个压缩包共约 76 GiB，另需预留解压空间。请保留原始场景名和帧顺序。

```bash
mkdir -p /data/SpatialBenchmark
hf download ropedia-ai/SpatialBenchmark dense.tar pointcloud.tar \
  --repo-type dataset --revision 7767f907ddf3462a3fae22675a04e0431f529f6a \
  --local-dir /data/SpatialBenchmark
tar -xf /data/SpatialBenchmark/dense.tar -C /data/SpatialBenchmark
tar -xf /data/SpatialBenchmark/pointcloud.tar -C /data/SpatialBenchmark
```

```text
/data/SpatialBenchmark/
├── dense/scannetpp/1ada7a0617/
│   ├── images/
│   ├── depths/
│   ├── poses/
│   ├── intrinsics/
│   └── meta.json
└── pointcloud/scannetpp/1ada7a0617/
    └── mesh_aligned_0.05.ply
```

在运行 WM3 前，可用以下命令在 CPU 上检查整个 Dense 分组。

```bash
python -m wm_common.spatialbench --model worldmirror3 --root /data/SpatialBenchmark --density dense --check-data
```

<a id="check-data"></a>

## 用 CPU 检查一个场景

用 `--check-data` 检查 `--scene` 指定的场景，无需加载权重或运行推理。按已下载的数据选择一条命令。

**Oxford Christ Church 02 · 319 帧**

```bash
python -m wm_common.evaluate --model delta3r --check-data --oxford /data/oxford_spires_processed \
  --scene oxford_spires/christ-church-02
```

**ScanNet++ · 100 帧**

```bash
python -m wm_common.evaluate --model delta3r --check-data --spatialbench /data/SpatialBenchmark \
  --scene scannetpp/scannetpp_1ada7a0617_dense
```

[开始评测](evaluation.md#run-one-scene)

<a id="depth-registration"></a>

<details>
<summary>7-Scenes 深度配准与校验失败排查</summary>

[读取器](../../wm_common/evaluation/data/eval/sevenscenes_depth.py)使用 [Kinect 标定](https://github.com/nianticlabs/simplerecon/blob/main/data_scripts/7scenes_preprocessing.py)将深度对齐到 RGB。圈中像素的深度从背景的 2.07 米变为叶片的 1.23 米。

| 配准前 | 配准后 |
|---|---|
| ![2.07 m](../../assets/depth-registration/before.png) | ![1.23 m](../../assets/depth-registration/after.png) |

[预存标记](../../wm_common/evaluation/data/eval/sevenscenes_invalid.npz)区分两种缺失值 0 和 65535。校验失败时请核对压缩包版本和帧顺序。

</details>

<a id="medium-and-sparse"></a>

## Medium 和 Sparse

选择 `split=medium` 或 `split=sparse`。每组各有 129 个场景，均无需下载 `dense.tar` 或 Oxford。

```bash
export SPATIALBENCH_ROOT=/data/SpatialBenchmark
split=medium
hf download ropedia-ai/SpatialBenchmark "$split.tar" \
  --repo-type dataset --revision 7767f907ddf3462a3fae22675a04e0431f529f6a \
  --local-dir "$SPATIALBENCH_ROOT"
tar -xf "$SPATIALBENCH_ROOT/$split.tar" -C "$SPATIALBENCH_ROOT"
```

**仅 Medium 需要** · 如果目录下还没有 `pointcloud/`，请将参考网格下载并解压到同一目录。

```bash
hf download ropedia-ai/SpatialBenchmark pointcloud.tar \
  --repo-type dataset --revision 7767f907ddf3462a3fae22675a04e0431f529f6a \
  --local-dir "$SPATIALBENCH_ROOT"
tar -xf "$SPATIALBENCH_ROOT/pointcloud.tar" -C "$SPATIALBENCH_ROOT"
```

[开始评测 Medium 或 Sparse](evaluation.md#medium-and-sparse)
