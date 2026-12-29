# Evaluate WorldMirror 3 and Delta3R

[Home](../../README.md) · [Guides](../README.md) · [简体中文](../zh/evaluation.md)

| Goal | Data | Evaluator |
|---|---|---|
| [Reproduce WorldMirror 3](#paper-protocol) | 109 SpatialBench Dense scenes | `wm_common.spatialbench` |
| [Reproduce Delta3R KV or VO](#run-the-full-benchmark) | 109 Dense + 10 Oxford Spires scenes | `wm_common.evaluate` |
| [Compare the models directly](#shared-dense) | The same 109 Dense scenes for both | `wm_common.evaluate` |
| [Evaluate Medium or Sparse](#medium-and-sparse) | 129 scenes per split | `wm_common.spatialbench` |

<a id="install"></a>

## Set up

After [Quick Start](../../README.md#quick-start), run `python -m pip install -e ".[eval]"`. [Prepare the data](evaluation-data.md) and replace `/data` with your storage path. Use a fresh output directory per run.

<a id="run-one-scene"></a>

<details>
<summary>Optional · Test one scene before a full run</summary>

Choose one Delta3R example. Both use the default streaming mode (`kv`).

**ScanNet++ · 100 frames with point cloud evaluation**

```bash
python -m wm_common.evaluate --model delta3r \
  --spatialbench /data/SpatialBenchmark --scene scannetpp/scannetpp_1ada7a0617_dense \
  --output outputs/scan
```

**Oxford · 319 frames, camera trajectory only**

```bash
python -m wm_common.evaluate --model delta3r \
  --oxford /data/oxford_spires_processed --scene oxford_spires/christ-church-02 \
  --output outputs/oxford
```

Read `spatialbench_summary.csv` for averages and `scenes.json` for individual scenes. To find other IDs, run `python -m wm_common.evaluate --model delta3r --list-scenes`.

</details>

<a id="paper-protocol"></a>

## Reproduce WorldMirror 3 on Dense

The WM3 paper evaluator processes all views together (`direct`). This run covers the first three columns of the [homepage table](../../README.md#performance). Runtime and 360° reconstruction require separate benchmarks.

```bash
python -m wm_common.spatialbench --model worldmirror3 --root /data/SpatialBenchmark \
  --density dense --output outputs/wm3_dense
```

Open `outputs/wm3_dense/spatialbench_summary.json`. If `dense.full_split` is `true`, compare the following values under `dense.scene_weighted` with the homepage. Each scene with a valid score counts once for that metric.

| Homepage metric | JSON key | Reference |
|---|---|---:|
| AUC@30° ↑ | `camera/auc_30` | 0.757 |
| AbsRel ↓ | `depth/abs_rel` | 0.072 |
| F-score ↑ | `pointcloud_pred_pose/f_score` | 0.724 |

<details>
<summary>Split completeness and scene counts per metric</summary>

- `full_split=false` means the run covered a subset or skipped required point cloud evaluation. For the full Dense result, remove scene filters and `--skip-pointcloud` and rerun in a fresh directory.
- `metric_counts` shows how many scenes contributed to each mean. KITTI Odometry lacks depth labels and only scenes with reference meshes contribute to F-score. The evaluator checks the expected counts automatically.

</details>

<a id="run-the-full-benchmark"></a>

## Reproduce Delta3R on Dense and Oxford

Choose the row to reproduce. Both runs use the same weights and all 119 scenes. `--recipe` selects the reconstruction mode.

**KV** processes one frame at a time and reuses cached attention keys and values.

```bash
python -m wm_common.evaluate --model delta3r --spatialbench /data/SpatialBenchmark --oxford /data/oxford_spires_processed \
  --recipe kv --output outputs/delta3r_kv
```

**VO** aligns 64-frame windows with a 16-frame overlap and uses CLS features to find loop closures.

```bash
python -m wm_common.evaluate --model delta3r --spatialbench /data/SpatialBenchmark --oxford /data/oxford_spires_processed \
  --recipe vo --output outputs/delta3r_vo
```

<a id="reference-results"></a>

Open `spatialbench_summary.csv` in the run directory. Find `SCENE_WEIGHTED_MEAN` and confirm `num_scenes` is 119. Divide `ATE/RMSRadius (%)` by 100 to get normalized ATE. `PC_Overall` is the Chamfer distance.

| Mode | AUC@30° ↑ | Normalized ATE ↓ | δ < 1.25 ↑ | AbsRel ↓ | F-score ↑ | Chamfer ↓ |
|---|---:|---:|---:|---:|---:|---:|
| KV | 0.6768 | 0.1772 | 0.9133 | 0.1177 | 0.5276 | 0.1095 |
| VO | 0.7302 | 0.1236 | 0.9139 | 0.1464 | 0.5221 | 0.1203 |

The [H20 native runs](installation.md#choose-a-backend) cover 66,415 frames. Depth scores use 98 scenes and point cloud scores use 26. Oxford contributes camera metrics only.

<details>
<summary>Resume a run, use two GPUs or evaluate your own weights</summary>

- To resume, add `--resume` to the original command. Keep the backend, data, weights, recipe and output directory unchanged.
- For two GPUs, replace `python -m wm_common.evaluate` with `torchrun --standalone --nproc-per-node=2 --module wm_common.evaluate`.
- To evaluate your own weights, add `--custom-checkpoint my_weights.pt`.

</details>

<a id="shared-dense"></a>

## Compare the models on the same 109 scenes

Run both models with `--recipe vo` on SpatialBench Dense only. Both use 64-frame windows with a 16-frame overlap and check for loop closures. WM3 processes sequences of up to 64 frames in one pass.

```bash
export SPATIALBENCH_ROOT=/data/SpatialBenchmark
python -m wm_common.evaluate --model worldmirror3 --spatialbench "$SPATIALBENCH_ROOT" --recipe vo --output outputs/wm3_dense_vo
python -m wm_common.evaluate --model delta3r --spatialbench "$SPATIALBENCH_ROOT" --recipe vo --output outputs/delta3r_dense_vo
```

Compare the `SCENE_WEIGHTED_MEAN` rows in both `spatialbench_summary.csv` files. Each must show `num_scenes=109`.

<details>
<summary>Depth preprocessing and trajectory metrics</summary>

- **Depth** · The shared evaluator [aligns raw 7-Scenes depth to RGB](evaluation-data.md#depth-registration). The WM3 paper evaluator uses the packaged depth maps. The set of pixels used for AbsRel can differ.
- **Trajectory** · The WM3 paper evaluator reports ATE in meters. The Delta3R table reports ATE divided by the RMS radius of the ground-truth trajectory.

</details>

<details>
<summary>Compare WM3 alignment modes with the same weights</summary>

Set `WM3_CHECKPOINT` to a local checkpoint and `OXFORD_ROOT` to the processed Oxford directory. For Dense alone, omit `--oxford` and its path. The comparison tool requires matching weights and scenes.

```bash
for recipe in direct vo; do
  python -m wm_common.evaluate --model worldmirror3 --recipe "$recipe" --checkpoint "$WM3_CHECKPOINT" \
    --spatialbench "$SPATIALBENCH_ROOT" --oxford "$OXFORD_ROOT" --output "outputs/$recipe"
done
python -m wm_common.compare outputs/direct outputs/vo > outputs/comparison.json
```

</details>

<a id="medium-and-sparse"></a>

## Evaluate Medium or Sparse

Use the WM3 paper evaluator for either model. Confirm that `medium.full_split` or `sparse.full_split` is `true` in `spatialbench_summary.json` and read `scene_weighted` under the same split.

<details>
<summary>Medium and Sparse (129 scenes each)</summary>

[Download the selected split](evaluation-data.md#medium-and-sparse). Set `split=medium` or `split=sparse`, check the data, then run one model command in the same shell.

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

To test one scene, add `--dataset robolab --max-scenes 1`. Both splits report AUC@30 and AbsRel. Medium also reports ATE in meters and F-score.

</details>
