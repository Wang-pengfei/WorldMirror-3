# 安装与排错

[首页](../../README_zh.md) · [文档](../README_zh.md) · [English](../en/installation.md)

[快速开始](../../README_zh.md#quick-start)在 Linux、Python 3.11 和 NVIDIA GPU 环境中一次安装两个模型和浏览器演示。运行 `python -m pip check` 检查依赖。

## 按需安装

| 任务 | 在仓库根目录执行 |
|---|---|
| 导出 GLB 点云 | `python -m pip install -e ".[glb]"` |
| 训练 | `python -m pip install -e ".[train]"` |
| 评测 | `python -m pip install -e ".[eval]"` |
| GLB、训练、评测及[扩展数据读取器](datasets.md#inputs-by-source) | `python -m pip install -e ".[all]"` |
| 全部依赖及测试 | `python -m pip install -e ".[test]"` |

转换 [KITScenes 原始数据](datasets.md#inputs-by-source)还需单独安装 KITScenes v1 Python SDK。读取已转换的 H5 文件只需安装 train 扩展。

<a id="choose-a-backend"></a>

## 可选的 Hopper 加速

两个模型在训练、推理和评测时都会自动选择注意力后端。使用 H100、H200 或 H20 时，运行一次以下命令即可启用 Hopper 加速，原有命令无需修改。

安装器会校验 [wheel 哈希](../../requirements/native-wheels.sha256)。MagiAttention 首次使用时会编译算子，需要 CUDA Toolkit 12.6、支持 C++17 的编译器（GCC 9 及以上）和可写缓存。

```bash
python scripts/install_native.py
```

<details>
<summary>查看实际使用的后端</summary>

- **训练** · 查看启动日志中的 `Attention`，或输出目录下 `acceleration.json` 的 `backend` 字段。
- **Python 推理** · 创建推理实例后，运行 `print(pipeline.backend)`。

如需单独验证已安装的 Hopper 算子，请将 `0` 换成空闲 GPU 的编号。以下命令会检查 BF16 前向和反向计算。

```bash
CUDA_VISIBLE_DEVICES=0 python -I scripts/verify_native.py --check-gpu
```

</details>

<details>
<summary>手动选择注意力后端</summary>

训练时用配置项 `acceleration.backend` 选择后端，推理和评测时用环境变量 `WM_BACKEND`。两者都默认为 `auto`。

| 模式 | 适用场景 |
|---|---|
| `auto`（默认） | 按 `native`、`fa2`、`torch` 的顺序选择第一个可用的后端。分布式训练时选择所有进程都能使用的后端。 |
| `native` | 在 Hopper 上使用 FlashAttention 3。Delta3R 还会用 MagiAttention 计算因果注意力，用 Triton 加速 FDA。 |
| `fa2` | 在已安装 `flash-attn` 2 的兼容 NVIDIA GPU（SM80 及以上）上使用 FlashAttention 2。 |
| `torch` | 使用 PyTorch 自带的 SDPA，适合排查问题或未安装可选注意力算子的环境。 |

手动指定的后端不可用时会报错。续训时请保持后端不变。

**以 PyTorch 为例** · 在[训练命令](../../README_zh.md#training)末尾加 `acceleration.backend=torch`，或在推理、评测命令前加 `WM_BACKEND=torch`。

训练配置为非 `auto` 值时，优先使用该配置。否则，Delta3R 会先读取 `DELTA3R_BACKEND`，再读取 `WM_BACKEND`。

**上下文并行** · 多卡训练时，若 `parallel.cp_size` 大于 1，建议保留 `parallel.cp_backend=auto`。这个参数单独控制上下文并行，符合条件时选用 MagiAttention（`magi`），其余情况使用 PyTorch（`torch`）。

</details>

<a id="cuda-build-help"></a>
<a id="linux-runtime-libraries"></a>

## 常见问题

**缺少 `GLIBCXX_3.4.32` 或 `libGL.so.1`** · 前者由 Hopper wheel 使用，后者由 Open3D 使用。遇到缺失提示时，先创建一次独立运行库环境。以后每次打开终端并激活项目环境后，重新执行第二行。

```bash
conda create -p "$CONDA_PREFIX/wm-libs" --override-channels -c conda-forge "libstdcxx>=14" libgl libglx libglvnd
export LD_LIBRARY_PATH="$CONDA_PREFIX/wm-libs/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

**编译失败** · 将 `CUDA_HOME` 指向 CUDA Toolkit 12.6，安装和推理时使用同一编译器。参见[编译器路径](../../scripts/build_native_wheels.sh)。 如果编译器找不到 `cuda_runtime_api.h` 或 `cusparse.h`，请检查 CUDA 运行时和 cuSPARSE 的开发头文件是否已安装。组件分开安装时，请在首次运行前将对应头文件目录加入 `CPATH`，库目录加入 `LIBRARY_PATH`。

**下载失败** · 重试或用 `--base-url` 指定同时包含两个 wheel 的 HTTPS 镜像。用 `--source` 可从[固定版本源码](../../requirements/native-sources.txt)编译。

**演示结果有差异** · wheel 内的 Delta3R 样例是宽 512 像素的完整预览视频。要使用原片和配套的 `previews/` 目录，运行 `python -m delta3r.demo --examples-dir /path/to/examples/videos`。首页命令中的相对路径以源码目录为准。

**天空过滤在 CPU 上运行** · 保持仓库指定的 ONNX Runtime GPU 版本。设置 `SKYSEG_PROVIDER=cuda` 可在 GPU 初始化失败时显示报错。
