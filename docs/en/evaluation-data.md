# Prepare evaluation data

[Home](../../README.md) · [Guides](../README.md) · [简体中文](../zh/evaluation-data.md)

Use [the evaluation environment](evaluation.md#install) and replace `/data` with your storage path. Already downloaded the data? [Check one scene on CPU](#check-data).

| Goal | Data |
|---|---|
| Try one sequence | [Oxford Christ Church 02](#oxford-spires) |
| WM3 Dense or compare both models | [SpatialBench Dense](#spatialbench-dense) (109 scenes) |
| Delta3R homepage scores | [Dense](#spatialbench-dense) + [all 10 Oxford sequences](#oxford-spires) |
| Medium or Sparse | [Download the selected split](#medium-and-sparse) |

<a id="oxford-spires"></a>

## Oxford Spires

Use the pinned version below. A [later update](https://huggingface.co/datasets/ori-drs/oxford_spires_dataset/commit/9eac362e9929df757eac82592fa220729f3c5354) changed white balance and renamed `christ-church-05`. Choose one download option.

### 1. Download the raw data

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
<summary>All 10 sequences (about 76 GB before preprocessing)</summary>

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

### 2. Preprocess the sequences

Run the bundled [Oxford script](../../tools/oxford.py) from the repository root. Point `--dataset_dir` at the directory containing `calibration/` and `sequences/`. Leave `images.zip` compressed. The same command works for one or all ten sequences.

```bash
python tools/oxford.py \
  --dataset_dir /data/oxford_spires_dataset \
  --output_dir /data/oxford_spires_processed
```

The script processes up to 3,840 frames per sequence on CPU and skips existing sequence directories. Use `--output_dir` as the evaluator’s `--oxford` path. The evaluator samples every 12th frame.

### 3. Check the output

For Christ Church 02, expect the following layout. [Run the CPU check](#check-data) to confirm the evaluator reads 319 frames.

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

The two archives total about 76 GiB. Allow additional space for extraction. Preserve scene names and frame order.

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

To check the entire Dense split on CPU before running WM3, use

```bash
python -m wm_common.spatialbench --model worldmirror3 --root /data/SpatialBenchmark --density dense --check-data
```

<a id="check-data"></a>

## Check one scene on CPU

Use `--check-data` to validate the scene selected by `--scene` without loading weights or running inference. Choose the dataset you downloaded.

**Oxford Christ Church 02 · 319 frames**

```bash
python -m wm_common.evaluate --model delta3r --check-data --oxford /data/oxford_spires_processed \
  --scene oxford_spires/christ-church-02
```

**ScanNet++ · 100 frames**

```bash
python -m wm_common.evaluate --model delta3r --check-data --spatialbench /data/SpatialBenchmark \
  --scene scannetpp/scannetpp_1ada7a0617_dense
```

[Run evaluation](evaluation.md#run-one-scene)

<a id="depth-registration"></a>

<details>
<summary>7-Scenes depth registration and checksum errors</summary>

The [reader](../../wm_common/evaluation/data/eval/sevenscenes_depth.py) aligns depth to RGB with [Kinect calibration](https://github.com/nianticlabs/simplerecon/blob/main/data_scripts/7scenes_preprocessing.py). At the circled pixel the registered depth changes from background (2.07 m) to leaf (1.23 m).

| Before | After |
|---|---|
| ![2.07 m](../../assets/depth-registration/before.png) | ![1.23 m](../../assets/depth-registration/after.png) |

[Saved flags](../../wm_common/evaluation/data/eval/sevenscenes_invalid.npz) distinguish missing values 0 and 65535. If checksums fail, verify the archive revision and frame order.

</details>

<a id="medium-and-sparse"></a>

## Medium and Sparse

Choose `split=medium` or `split=sparse`. Each split has 129 scenes. Neither requires `dense.tar` or Oxford.

```bash
export SPATIALBENCH_ROOT=/data/SpatialBenchmark
split=medium
hf download ropedia-ai/SpatialBenchmark "$split.tar" \
  --repo-type dataset --revision 7767f907ddf3462a3fae22675a04e0431f529f6a \
  --local-dir "$SPATIALBENCH_ROOT"
tar -xf "$SPATIALBENCH_ROOT/$split.tar" -C "$SPATIALBENCH_ROOT"
```

**Medium only** · If `pointcloud/` is missing, download the reference meshes into the same directory.

```bash
hf download ropedia-ai/SpatialBenchmark pointcloud.tar \
  --repo-type dataset --revision 7767f907ddf3462a3fae22675a04e0431f529f6a \
  --local-dir "$SPATIALBENCH_ROOT"
tar -xf "$SPATIALBENCH_ROOT/pointcloud.tar" -C "$SPATIALBENCH_ROOT"
```

[Run Medium or Sparse evaluation](evaluation.md#medium-and-sparse)
