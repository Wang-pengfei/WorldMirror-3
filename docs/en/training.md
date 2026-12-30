# Training and resume

[Home](../../README.md) · [Guides](../README.md) · [简体中文](../zh/training.md)

## First run on one GPU

After [Quick Start](../../README.md#quick-start), run these commands from the repository root. Set `MODEL=delta3r` to use Delta3R. Both models share the same data.

```bash
python -m pip install -e ".[train]"
python -m wm_common.datasets prepare runs/tartan --tartanair
MODEL=worldmirror3
python -m wm_common.train --config-name train_tartanair model=$MODEL
```

Prepare once. The command downloads about 230 MB of TartanAir V1 and V2 samples. Each trajectory contributes 64 training frames and the next 64 validation frames. After 60 updates, compare the checkpoint with the public weights.

```bash
python -m scripts.tartanair_eval --model "$MODEL" --weights hf "runs/tartan/$MODEL/checkpoints/step=60.ckpt"
```

[Check other trajectories](#tartanair-val) · [Use your H5 files](#custom-data) · [Four GPUs](#four-gpus) · [CPU test](#cpu)

<a id="resume"></a>

## Resume from step 60

In the same shell, run the following command to reach **200 total steps**. It restores the model, optimizer, schedule and sampling position. Keep the original plan and parallel layout.

```bash
python -m wm_common.train --config-name train_tartanair model=$MODEL \
  train.resume="runs/tartan/$MODEL/checkpoints/last.ckpt" trainer.max_steps=200 train.save_every_n_steps=200
```

For a new run initialized from weights only, use `train.pretrained=/path/to/weights.pt` and a new `output_dir`. For Delta3R inference, use `python -m delta3r.pipeline` with `--custom-checkpoint`.

<a id="custom-data"></a>

## Train on your own H5 files

Start with [one converted scene](datasets.md#convert) or [existing H5 files](datasets.md#existing-h5). Use `data/packed` as the parent folder, with one subfolder per source. The commands below create a fresh plan and train on one GPU.

```bash
python -m wm_common.datasets prepare runs/custom --data-root data/packed --replicas 1 --plan-steps 200
python -m wm_common.train model=worldmirror3 data.packed_run=runs/custom \
  trainer.max_steps=200 scheduler.max_steps=200 train.save_every_n_steps=200
```

`--plan-steps` counts batches, `trainer.max_steps` counts optimizer updates and `scheduler.max_steps` sets the learning rate horizon. The example uses one batch per update. Keep the source files in place. To change the dataset or frame order, prepare a new run.

<a id="four-gpus"></a>

## Scale to four GPUs

This example reuses the TartanAir plan. The number of data replicas is `total GPUs / (SP × CP)`. Here `4 / (2 × 2) = 1`, so the existing plan fits. If that count changes, prepare a new plan with the matching `--replicas`.

```bash
torchrun --standalone --nproc-per-node=4 --module wm_common.train --config-name train_tartanair \
  model=delta3r trainer.devices=4 strategy.type=fsdp parallel.sp_size=2 parallel.cp_size=2 output_dir=runs/fsdp
```

For repeatability, set `trainer.deterministic=true` from the first step. Keep hardware, software and parallel layout fixed. Deterministic kernels may take more time and memory.

<a id="mixtures"></a>

## Multi-dataset training reference

**Validation scope.** We tested selected samples and existing H5 files. We have not repeated the full download, conversion and training workflow for every dataset. Check [one scene per source](datasets.md#convert) before scaling up.

| Recipe | Data | Sampling |
|---|---|---|
| [WorldMirror 3](../../wm_common/configs/data/multiview.yaml) | 50 native sources with metadata and overlap files | Online, 24–64 views, scale from all views |
| [Delta3R](../../wm_common/configs/data/temporal.yaml) | 42 ordered sources | Planned clips of 64–320 frames, scale from the first eight |

<details>
<summary>WorldMirror 3 · native multi-view H5</summary>

Match [paths.yaml](../../wm_common/configs/paths.yaml) to your folders. The example selects both TartanAir versions. Remove `data.include` only when the full mixture is available.

```bash
DATA_ROOT="$PWD/data/native" python -m wm_common.train --config-name train_multiview 'data.include=[tartanair]'
```

The preset uses eight GPUs, 50,000 updates and a 50,000-token budget per replica. For existing `train_h5` checkpoints, keep [that preset](../../wm_common/configs/train_h5.yaml) and its original layout. Full checkpoints preserve the original batch order. Starting from weights alone uses the updated sampler.

</details>

<details>
<summary>Delta3R · temporal H5</summary>

The full recipe requires all listed directories. For a subset, copy [temporal.yaml](../../wm_common/configs/data/temporal.yaml), keep only your sources in `data.datasets` and replace `--recipe temporal` with `--config my.yaml`.

```bash
python -m wm_common.datasets prepare runs/video --recipe temporal --data-root data/packed
python -m wm_common.train --config-name train_temporal
```

The plan stores 107,500 batches for two replicas. Training runs for 100,000 updates. To reduce memory use, try `frames: [64, 64]`, `pixels: [131072, 131072]` and `max_batch_frames: 64` in `data.sampler`.

</details>

<a id="cpu"></a>

## Test WM3 on CPU

Run two CPU steps with a smaller model and synthetic data. No downloads are needed.

```bash
python -m wm_common.train --config-name train_smoke trainer.accelerator=cpu \
  model.embed_dim=64 model.num_heads=4 'model.serial_patch_size=[37,23]'
```

<a id="tartanair-val"></a>

## Check generalization

The homepage uses later frames of P000. For an independent test, download P001 and P002 for the same environments in V1 and V2. Extract them beside P000 and keep them out of the training plan.

<details>
<summary>Convert 64 frames per trajectory and compare checkpoints</summary>

```bash
mkdir -p runs/tartan/val/{v1,v2}
for seq in P001 P002; do
  python -m wm_common.datasets convert tartanair "runs/tartan/raw/abandonedfactory/Easy/$seq" \
    "runs/tartan/val/v1/$seq.h5" --limit 64
  python -m wm_common.datasets convert tartanair_v2 "runs/tartan/raw/AbandonedCable/Data_easy/$seq" \
    "runs/tartan/val/v2/$seq.h5" --camera lcam_front --limit 64
done
```

Choose one model. `--weights` compares the released weights (`hf`) with the step 60 checkpoint. The `mean` row weights all four trajectories equally.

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

The table below uses separate 100- and 200-step runs. On these four trajectories the released weights (step 0) had the lowest errors.

| Model | Steps | AbsRel ↓ | Rotation (°) ↓ |
|---|---:|---:|---:|
| WorldMirror 3 | 0 | 0.0577 | 0.711 |
| WorldMirror 3 | 100 | 0.0718 | 0.831 |
| WorldMirror 3 | 200 | 0.0732 | 0.796 |
| Delta3R | 0 | 0.0678 | 1.035 |
| Delta3R | 200 | 0.0910 | 1.427 |

</details>
