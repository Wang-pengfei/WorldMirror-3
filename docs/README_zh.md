# WorldMirror 3 与 Delta3R

[首页](../README_zh.md) · [English](README.md)

第一次使用？先[重建一个场景](../README_zh.md#quick-start)，或[启动浏览器演示](../README_zh.md#interactive-demo)。所有命令默认在仓库根目录运行。

| 任务 | 从这里开始 |
|---|---|
| 配置 GPU | [安装与排错](zh/installation.md) · [Hopper 加速](zh/installation.md#choose-a-backend) |
| 使用重建结果 | [读取相机和逐帧结果](#read-results) |
| 训练模型 | [60 步示例](../README_zh.md#training) · [续训与多卡训练](zh/training.md) |
| 用自己的数据训练 | [准备训练数据](zh/datasets.md) · [开始训练](zh/training.md#custom-data) |
| 复现指标 | [选择评测任务](zh/evaluation.md) · [下载所需数据](zh/evaluation-data.md) |

<a id="read-results"></a>

## 用 Python 读取结果

直接打开[快速开始](../README_zh.md#quick-start)生成的输出目录，无需加载模型权重。WorldMirror 3 用 `outputs/wm3`，Delta3R 用 `outputs/delta3r`。

`scene.c2w` 保存从相机坐标系到世界坐标系的位姿，`scene.intrinsics` 保存相机内参。帧编号从 0 开始。

```python
from wm_common.results import Reconstruction

scene = Reconstruction("outputs/wm3")
print(len(scene), scene.c2w.shape, scene.intrinsics.shape)
first_frame = scene.frame(0)
```

用 `python -m worldmirror3.pipeline --help` 或 `python -m delta3r.pipeline --help` 查看输入和导出选项。
