# Installation and troubleshooting

[Home](../../README.md) · [Guides](../README.md) · [简体中文](../zh/installation.md)

[Quick Start](../../README.md#quick-start) installs both models and browser demos on Linux with Python 3.11 and an NVIDIA GPU. Run `python -m pip check` to check dependencies.

## Optional packages

| Task | Run from the repository root |
|---|---|
| GLB point cloud export | `python -m pip install -e ".[glb]"` |
| Training | `python -m pip install -e ".[train]"` |
| Evaluation | `python -m pip install -e ".[eval]"` |
| GLB, training, evaluation and [extra readers](datasets.md#inputs-by-source) | `python -m pip install -e ".[all]"` |
| All packages and tests | `python -m pip install -e ".[test]"` |

Converting [raw KITScenes data](datasets.md#inputs-by-source) also requires the separately distributed KITScenes v1 Python SDK. You can read converted H5 files with the train extra alone.

<a id="choose-a-backend"></a>

## Optional Hopper acceleration

Both models choose an attention backend automatically for training, inference and evaluation. On H100, H200 or H20, run this once to enable Hopper kernels. No changes to your usual commands are needed.

The installer checks the [wheel hashes](../../requirements/native-wheels.sha256). MagiAttention compiles kernels on first use and needs CUDA Toolkit 12.6, a C++17 compiler (GCC 9+) and a writable cache.

```bash
python scripts/install_native.py
```

<details>
<summary>Check which backend is active</summary>

- **Training** · Check `Attention` in the startup log or `backend` in the output directory’s `acceleration.json`.
- **Python inference** · Run `print(pipeline.backend)` on your pipeline instance.

To test the installed Hopper kernels separately, replace `0` with an idle GPU index. This checks BF16 forward and backward passes.

```bash
CUDA_VISIBLE_DEVICES=0 python -I scripts/verify_native.py --check-gpu
```

</details>

<details>
<summary>Choose an attention backend manually</summary>

Training uses `acceleration.backend`. For inference and evaluation, set the `WM_BACKEND` environment variable. Both default to `auto`.

| Mode | When to use it |
|---|---|
| `auto` (default) | Choose the first available backend in this order — `native`, `fa2`, `torch`. Distributed training uses a backend available on every rank. |
| `native` | Use FlashAttention 3 on Hopper. Delta3R also uses MagiAttention for causal attention and Triton for FDA. |
| `fa2` | Use FlashAttention 2 on compatible NVIDIA GPUs (SM80+) with `flash-attn` 2 installed. |
| `torch` | Use PyTorch SDPA to troubleshoot issues or run without optional attention packages. |

A forced mode fails if unavailable. Keep the same backend when resuming training.

**Example using PyTorch** · Append `acceleration.backend=torch` to a [training command](../../README.md#training), or prefix an inference or evaluation command with `WM_BACKEND=torch`.

A non-`auto` training setting overrides environment variables. Otherwise, Delta3R checks `DELTA3R_BACKEND` before `WM_BACKEND`.

**Context parallelism** · For multi-GPU training with `parallel.cp_size` greater than 1, keep `parallel.cp_backend=auto`. This separate setting selects MagiAttention (`magi`) for supported configurations and PyTorch (`torch`) otherwise.

</details>

<a id="cuda-build-help"></a>
<a id="linux-runtime-libraries"></a>

## Troubleshooting

**Missing `GLIBCXX_3.4.32` or `libGL.so.1`** · The first is required by the Hopper wheels, the second by Open3D. If either is missing, create this environment once, then run the export in each new shell after activating the project environment.

```bash
conda create -p "$CONDA_PREFIX/wm-libs" --override-channels -c conda-forge "libstdcxx>=14" libgl libglx libglvnd
export LD_LIBRARY_PATH="$CONDA_PREFIX/wm-libs/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

**Compilation fails** · Point `CUDA_HOME` at CUDA Toolkit 12.6. Use the same compiler for installation and inference. See [compiler paths](../../scripts/build_native_wheels.sh). If the compiler cannot find `cuda_runtime_api.h` or `cusparse.h`, check that the CUDA runtime and cuSPARSE development headers are installed. For a split toolkit, add their include directories to `CPATH` and their library directories to `LIBRARY_PATH` before the first run.

**Download fails** · Retry or use `--base-url` with an HTTPS mirror containing both wheels. Use `--source` to build from [pinned sources](../../requirements/native-sources.txt).

**Demo results differ** · The wheel uses full-length 512-pixel-wide Delta3R previews. To use original videos and their `previews/` folder, run `python -m delta3r.demo --examples-dir /path/to/examples/videos`. The homepage CLI paths assume a source checkout.

**Sky filter runs on CPU** · Keep the pinned ONNX Runtime GPU version. Set `SKYSEG_PROVIDER=cuda` to report GPU initialization failures.
