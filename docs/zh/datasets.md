# 准备训练数据

[首页](../../README_zh.md) · [文档](../README_zh.md) · [English](../en/datasets.md)

完成[快速开始](../../README_zh.md#quick-start)后，在仓库根目录运行 `python -m pip install -e ".[train]"`。按手头的数据选择入口。

| 手头的数据 | 从这里开始 |
|---|---|
| 还没有数据 | [自动准备 TartanAir V1 和 V2](training.md) 或 [CPU 数据自检](#sample) |
| 原始文件 | [查找下载链接和所需文件](#inputs-by-source)，再[转换一个场景](#convert) |
| 已有 H5 | [检查目录结构](#existing-h5)，然后[开始训练](training.md#custom-data) |

**多数据集预处理流程仅供参考。** 我们检查了部分样例和已有 H5，尚未逐个数据集重新下载并验证从转换到训练的完整流程。建议先用一个场景核对相机、深度和帧顺序，再批量处理。

<a id="convert"></a>

## 转换并检查一个场景

以 TartanAir V1 为例，将 `image_left/`、`depth_left/` 和 `pose_left.txt` 放在 `data/raw/P000/` 下。示例将 64 帧写入一个 H5。转换整条轨迹时去掉 `--limit 64`。

```bash
mkdir -p data/packed/tartanair
python -m wm_common.datasets convert tartanair data/raw/P000 data/packed/tartanair/P000.h5 --limit 64
python -m wm_common.datasets check data/packed/tartanair/P000.h5 tartanair --full
```

检查通过后，用 `--data-root data/packed` [生成计划并训练](training.md#custom-data)。其他数据源的名称和参数见[数据源列表](#inputs-by-source)及 `python -m wm_common.datasets convert --help`。

<a id="existing-h5"></a>

## 使用已有 H5

时序计划按[数据源名称](../../wm_common/configs/data/temporal.yaml)查找子目录。只放训练场景，默认计划要求每条数据流至少有 64 个可用帧。两个数据源的目录示例如下。

```text
data/packed/
├── tartanair/P000.h5
└── tartanair_v2/P000.h5
```

训练前可先抽查几个文件，再[启动训练](training.md#custom-data)。如果使用带场景元数据的 WM3 原生多视图文件，请参考[多视图配置](training.md#mixtures)。

```bash
python -m wm_common.datasets check data/packed tartanair --files 5 --frames 3 --seed 42
```

自定义 RGB-D 帧的打包参数见 `python -m wm_common.datasets pack --help`。[写入器](../../wm_common/data/preprocess/pack.py)需要对齐的 RGB、以米为单位的 Z 深度、相机坐标系法线、内参及 OpenCV 相机到世界的位姿。

<details>
<summary>原生 H5 的相机选择和采样规则</summary>

普通数据流按文件中的帧顺序读取。以下数据源需要额外元数据或特定的相机选择规则。

| 原生 H5 | 时序训练使用的帧 |
|---|---|
| ASE、MidAir、ScanNet、TartanAir V1/V2 | 同一场景的有序帧 |
| KITTI-360、TartanGround | 每个片段固定一个相机或立方体面 |
| BEHAVIOR-1K | 头部与两侧腕部的采样权重为 7 : 1.5 : 1.5 |
| KITScenes | 所有满足长度要求的相机 |
| Rawmantic | 参考相机（`cam0`） |
| CO3D v2 | 按数字帧名排序，逐帧读取 `hw` |
| A2D2、CARD、DDAD、DSEC、PandaSet、Waymo v2 | 每个片段选一个可用相机，使用稠密深度和 MoGe 法线 |
| Holo360D、PanoCARLA | 每个片段选一个立方体面，上下两面的权重各为一个侧面的 5% |
| ScanNet++ DSLR 及 DSLR + iPhone | 每个片段只用一种设备，按位姿突变或帧号断点切分，保留至少 64 帧的连续片段 |
| MatrixCity | `aerial/` 使用 A4 网格游走，`street/` 沿道路游走并保持相机朝向 |
| ADT | 原生时序训练优先用合成 RGB，缺失时用实拍 RGB |
| GauUScene | 逐帧读取 `depth_shape` |
| Xperience | 按置信度过滤深度并对齐 RGB |

新建的 v4 计划会保留 GauUScene、Mill19 和 UrbanScene3D 的稀疏深度观测。多个点落到同一像素时取最近深度。续训请沿用原计划，已有文件需要使用新规则时请另建计划。

请只提供训练场景。新建时序索引时会跳过 DDAD、DSEC、PandaSet 和 Waymo v2 的验证与测试目录，以及 Virtual KITTI 2 的 Scene20。已有场景索引优先。如需使用全部可用相机，请从原生 H5 目录准备新计划，不要复制旧 JSON 索引。已有计划沿用原来的数据流。单相机转换文件只包含转换时选中的相机。

MatrixCity 的 A4 采样需要原始位姿表和上述子目录。两类场景都满足条件时，各以 0.5 的概率抽取。游走可能重访地点，公开混合配方对这类轨迹单独设置 90% 的重复帧上限（`matrixcity_max_repeat_fraction`），其余数据仍为 10%。平铺或已转换的场景沿用存储顺序。

每个入选序列至少需要 64 帧。WM3 在线采样保留原有的相机选择方式，也可配合原有共视文件使用 MegaDepth-X。

</details>

<details>
<summary>准备 WorldMirror 3 原生多视图数据</summary>

运行 `python -m wm_common.datasets multiview --help` 查看[参考工具](../../wm_common/data/preprocess/multiview)。这些工具读取已整理的场景，批量处理前请先查看对应模块开头的输入说明。以 OmniObject3D 为例，准备对齐的 RGB、深度和相机文件后，可先打包一个场景。

```bash
python -m wm_common.datasets multiview omniobject3d --help
python -m wm_common.datasets multiview omniobject3d --src_root data/raw/omniobject3d \
  --out_root data/native/omniobject3d_h5 --limit_scenes 1 --num_workers 1
```

| 输入 | 工具 |
|---|---|
| Habitat、MegaDepth、Matterport3D、OmniObject3D、SAIL-VOS、Unreal4K | 依次使用 `habitat`、`megadepth`、`mp3d`、`omniobject3d`、`sailvos`、`unreal4k` |
| 已解包且带相机和法线文件的 ScanNet 场景 | 使用 `scannet`，原始 `.sens` 文件使用 `convert scannet` |
| Taskonomy 单栋建筑 H5 和 MoGe 法线 | 用 `taskonomy` 重新打包法线，用 `build_taskonomy_covis` 构建共视图 |
| 需要补充共视图的已有场景 | 使用 `build_h5_streaming_covis` 或 `build_streaming_covis_sidecars` |

MegaDepth-X 需要[已有的原生 H5](../../wm_common/data/loaders/megadepth_x_h5.py) 和配套共视文件，仓库未提供原始数据转换器。训练方法见[多视图配置](training.md#mixtures)。

</details>

<a id="sample"></a>

## 在 CPU 上检查数据流程

这个独立示例会下载 BEHAVIOR-1K 和 A2D2 样例，完成转换，再从每个数据源读回一个完整片段。请使用新的运行目录，无需模型权重。

```bash
python -m wm_common.datasets prepare runs/demo --demo
python -m wm_common.datasets replay runs/demo/data runs/demo/config.yaml runs/demo/plan --full-clips
```

检查自己的计划时，替换第二条命令中的三处 `runs/demo`。回放默认使用 Delta3R 的归一化方式，添加 `--model worldmirror3` 可切换到 WM3。

<a id="inputs-by-source"></a>

## 查找数据源

将第一列的标识传给 `convert`，并遵守数据提供方的访问和许可条款。需要额外解码器和 COLMAP 支持时运行 `python -m pip install -e ".[train-extras]"`。部分数据源还需专用工具。

<details>
<summary>展开 42 个数据源的下载链接与输入要求</summary>

| 数据源 | 单个场景所需输入 |
|---|---|
| [ase](https://facebookresearch.github.io/projectaria_tools/docs/open_datasets/aria_synthetic_environments_dataset/ase_download_dataset) | 704 像素房间序列，含 RGB、深度和 trajectory.csv |
| [midair](https://midair.ulg.ac.be/download.html) | color_left/trajectory_*，与 color_left 同级放置 depth 和 sensor_records.hdf5 |
| [tartanair](https://huggingface.co/datasets/theairlabcmu/tartanair/tree/main/abandonedfactory/Easy) | P000 下的 image_left、depth_left 和 pose_left.txt |
| [tartanair_v2](https://huggingface.co/datasets/theairlabcmu/tartanair2/tree/main/AbandonedCable/Data_easy) | P000 下同一相机的图像、深度和位姿，使用 `--camera lcam_front` |
| [tartanground](https://huggingface.co/datasets/theairlabcmu/TartanGround/tree/main/AbandonedCable/Data_diff/P1000) | P1000 下六个方向的图像、深度和位姿 |
| [kitti360](https://www.cvlibs.net/datasets/kitti-360/download.php) | data_poses/DRIVE 及对应的 data_2d_raw 和 Velodyne 扫描 |
| [adt](https://facebookresearch.github.io/projectaria_tools/docs/open_datasets/aria_digital_twin_dataset/dataset_download) | RGB 和深度 VRS、元数据、标定和位姿 |
| [bedlam](https://bedlam.is.tue.mpg.de/) | PNG 序列及对应的 EXR 深度和相机文件 |
| [behavior1k](https://huggingface.co/datasets/behavior-1k/2025-challenge-demos) | 单条轨迹的 Parquet 及对应的头部 RGB 和深度视频 |
| [blendedmvs](https://github.com/YoYo000/BlendedMVS) | BlendedMVS+ 场景中的图像、相机和深度 |
| [matrixcity](https://github.com/city-super/MatrixCity) | 同一区块的 transforms_train.json、RGB 和深度目录 |
| [mvs_synth](https://huggingface.co/datasets/phuang17/MVS-Synth) | GTAV_1080/0079 及图像、位姿、深度 |
| [scenenet](https://www.imperial.ac.uk/dyson-robotics-lab/downloads/scenenet-rgb-d-software/) | 训练序列及对应的轨迹 protobuf |
| [vkitti2](https://europe.naverlabs.com/research/computer-vision/proxy-virtual-worlds-vkitti-2/) | Scene01/overcast 下的 RGB、深度和相机文本文件 |
| [xperience](https://huggingface.co/datasets/ropedia-ai/xperience-10m) | 单条轨迹的 stereo_left.mp4 和 annotation.hdf5 |
| [holo360d](https://huggingface.co/datasets/ouou123/Holo360D/tree/main/train) | 场景中的 rgb、depth/mesh_depth、mask 和位姿 |
| [panocarla](https://huggingface.co/datasets/Soon122/PanoCARLA) | 包含 rgb、depth、poses 和 seg 的 PVDepth H5 |
| [rawmantic](https://github.com/Rawmantic/Dataset3D#download) | Dataset3D 轨迹中的左相机 RGB、深度和位姿 |
| [scannet](https://github.com/ScanNet/ScanNet#scannet-data) | 一个训练场景的 .sens 文件 |
| [scannetpp_dslr](https://scannetpp.mlsg.cit.tum.de/) | 对齐网格、单反 resized_images 和 COLMAP 标定 |
| [scannetpp_dslr_iphone](https://scannetpp.mlsg.cit.tum.de/) | 除上述 DSLR 数据外，还需同场景的 iPhone rgb.mkv 和标定，使用 `--camera iphone` |
| [hypersim](https://github.com/apple-aiml-research/ml-hypersim) | _detail/cam_00 及 RGB 预览、距离 HDF5 和元数据 |
| [pointodyssey](https://github.com/y-zheng18/point_odyssey) | 训练场景的 anno.npz、rgbs 和 depths |
| [spring](https://spring-benchmark.org/) | 同一训练场景的左图、左视差和相机数据 |
| [wildrgbd](https://github.com/wildrgbd/wildrgbd) | 带元数据、相机位姿、RGB 和深度的场景目录 |
| [co3d](https://github.com/facebookresearch/co3d) | CO3Dv2 类别标注与序列帧 |
| [gtasfm](https://github.com/HKUST-Aerial-Robotics/Flow-Motion-Depth) | 一个含逐帧数据的训练 HDF5 |
| [omnigame](https://huggingface.co/datasets/InternRobotics/OmniWorld/tree/main/annotations/OmniWorld-Game) | 同一分组的 RGB、深度和元数据包 |
| [droid](https://droid-dataset.github.io/droid/the-droid-dataset) | 轨迹 H5、MP4 及匹配的 OmniWorld 双目深度和相机信息，使用 `--camera SERIAL` |
| [ddad](https://github.com/TRI-ML/packnet-sfm) | 场景 JSON、标定和扫描数据，使用 `--camera CAMERA_01` |
| [pandaset](https://github.com/scaleapi/pandaset-devkit) | 一段行车记录的相机、激光雷达和标定数据 |
| [card](https://huggingface.co/datasets/CARD-Data/CARD-Germany-Batch1) | 行驶序列中的 img/cam_1、agg_depth/cam_1 和轨迹 JSON |
| [kitscenes](https://huggingface.co/datasets/KIT-MRT/KITScenes-Multimodal) | 旧版 v1.0.1 场景、位姿与标定。转换原始数据时需单独安装 KITScenes v1 Python SDK。 |
| [waymo_v2](https://waymo.com/open/data/perception/) | camera_image/SEGMENT.parquet 及同段的 camera_calibration、lidar_calibration、lidar 和 lidar_pose |
| [uavscenes](https://huggingface.co/datasets/sijieaaa/UAVScenes) | 同一区间的 CAM、LIDAR、sampleinfos_interpolated.json 和[标定文件](https://github.com/sijieaaa/UAVScenes/blob/main/calibration_results.py) |
| [a2d2](https://a2d2-dataset.github.io/) | 正前方相机、激光雷达和标定，使用 `--estimate-poses` |
| [dsec](https://dsec.ifi.uzh.ch/dsec-datasets/download/) | 校正后的左图、视差和标定，使用 `--estimate-poses` |
| [mapfree](https://nianticspatial.com/research/map-free/dataset) | seq1 及上级目录的 intrinsics.txt 和 poses.txt。转换 64 帧需提供 67 张图。 |
| [dl3dv](https://huggingface.co/datasets/DL3DV/DL3DV-ALL-4K) | 场景图像与 transforms.json |
| [gauuscene](https://saliteta.github.io/CUHKSZ_SMBU/) | 图像与对应的 sparse/0 模型 |
| [mill19](https://github.com/cmusatyalab/mega-nerf) | Building 或 Rubble 的 train/rgbs 和 [CityGaussian](https://github.com/Linketic/CityGaussian/blob/main/doc/data_preparation.md) 训练模型 |
| [urbanscene3d](https://github.com/Linxius/UrbanScene3D) | Residence 或 Sci-Art V1 图像、Mega-NeRF 映射和 CityGaussian 训练模型 |

</details>
