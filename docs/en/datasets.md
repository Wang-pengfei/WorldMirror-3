# Prepare training data

[Home](../../README.md) · [Guides](../README.md) · [简体中文](../zh/datasets.md)

After [Quick Start](../../README.md#quick-start), run `python -m pip install -e ".[train]"` from the repository root. Choose one starting point.

| What you have | Start here |
|---|---|
| No data yet | [Automatic TartanAir V1 + V2 example](training.md) or [CPU data check](#sample) |
| Raw files | [Find the source and required files](#inputs-by-source), then [convert one scene](#convert) |
| H5 files | [Check the folder layout](#existing-h5) and [train](training.md#custom-data) |

**Multi-dataset preprocessing is a reference.** We checked selected samples and existing H5 files. We have not downloaded every dataset again and verified every step from conversion through training. Start with one scene and check its camera, depth and frame order before converting more.

<a id="convert"></a>

## Convert and check one scene

For TartanAir V1, put `image_left/`, `depth_left/` and `pose_left.txt` under `data/raw/P000/`. This example writes 64 frames to one H5. Remove `--limit 64` to convert the full trajectory.

```bash
mkdir -p data/packed/tartanair
python -m wm_common.datasets convert tartanair data/raw/P000 data/packed/tartanair/P000.h5 --limit 64
python -m wm_common.datasets check data/packed/tartanair/P000.h5 tartanair --full
```

After the check, [prepare a plan and train](training.md#custom-data) with `--data-root data/packed`. For other sources, use the [source key and options](#inputs-by-source) with `python -m wm_common.datasets convert --help`.

<a id="existing-h5"></a>

## Use existing H5 files

For a temporal plan, use a subfolder named after each [source key](../../wm_common/configs/data/temporal.yaml). Include only training scenes. The default plan needs at least 64 usable frames per stream. For example, with two sources the layout can be

```text
data/packed/
├── tartanair/P000.h5
└── tartanair_v2/P000.h5
```

Check a few files before [training](training.md#custom-data). For native WM3 multi-view files with scene metadata, use the [multi-view recipe](training.md#mixtures).

```bash
python -m wm_common.datasets check data/packed tartanair --files 5 --frames 3 --seed 42
```

For custom aligned RGB-D frames, see `python -m wm_common.datasets pack --help`. The [writer](../../wm_common/data/preprocess/pack.py) expects RGB, Z-depth in meters, camera-space normals, intrinsics and OpenCV camera-to-world poses.

<details>
<summary>Native H5 camera selection and sampling rules</summary>

Ordinary streams use stored frame order. Some sources need additional metadata or specific camera selection.

| Native H5 | Stream used for temporal training |
|---|---|
| ASE, MidAir, ScanNet, TartanAir V1/V2 | Ordered frames from one scene |
| KITTI-360, TartanGround | One camera or one cube face per clip |
| BEHAVIOR-1K | Head and two wrists, weighted 7 : 1.5 : 1.5 |
| KITScenes | All eligible cameras |
| Rawmantic | Reference camera (`cam0`) |
| CO3D v2 | Numeric frame names and per-frame `hw` |
| A2D2, CARD, DDAD, DSEC, PandaSet, Waymo v2 | One available camera per clip, with dense depth and MoGe normals |
| Holo360D, PanoCARLA | One cube face per clip. Each polar face has 5% of a side face’s weight |
| ScanNet++ DSLR and DSLR + iPhone | One device per clip. Keep runs of at least 64 frames, split at pose jumps or frame number gaps |
| MatrixCity | A4 grid walks in `aerial/` and fixed-view road walks in `street/` |
| ADT | Native temporal training prefers synthetic RGB when available and otherwise uses real RGB |
| GauUScene | Per-frame `depth_shape` |
| Xperience | Confidence-filtered depth aligned to RGB |

New v4 plans preserve sparse depth observations in GauUScene, Mill19 and UrbanScene3D. When points land on the same pixel, the closest depth wins. Keep the original plan for resume. Generate a fresh plan to apply the new rules to existing files.

Supply training scenes only. New temporal scans exclude validation and test folders for DDAD, DSEC, PandaSet and Waymo v2, and Scene20 for Virtual KITTI 2. An existing scene index takes precedence. To use all available cameras, prepare a new run from the native H5 directories without copying the old JSON indexes. Existing plans keep their original streams. A converted single-camera file only contains the selected camera.

MatrixCity needs the original pose tables and domain directories for A4. When both domains qualify, the sampler draws each with probability 0.5. Walks can revisit locations, so the public recipes allow up to 90% repeated rows for these walks (`matrixcity_max_repeat_fraction`). The ordinary 10% limit applies elsewhere. Flat or converted scenes keep their stored order.

Each indexed sequence needs at least 64 frames. WM3's online sampler retains its camera selection and can also use MegaDepth-X with its original covisibility files.

</details>

<details>
<summary>Prepare native multi-view data for WorldMirror 3</summary>

Use `python -m wm_common.datasets multiview --help` to list the [reference tools](../../wm_common/data/preprocess/multiview). These tools expect prepared scenes. Check the input layout in the corresponding module before processing a full dataset. For example, to pack one OmniObject3D scene with aligned RGB, depth and camera files, run the following commands.

```bash
python -m wm_common.datasets multiview omniobject3d --help
python -m wm_common.datasets multiview omniobject3d --src_root data/raw/omniobject3d \
  --out_root data/native/omniobject3d_h5 --limit_scenes 1 --num_workers 1
```

| Input | Tool |
|---|---|
| Habitat, MegaDepth, Matterport3D, OmniObject3D, SAIL-VOS, Unreal4K | `habitat`, `megadepth`, `mp3d`, `omniobject3d`, `sailvos`, `unreal4k` |
| Extracted ScanNet scenes with camera files and normals | `scannet` (use `convert scannet` for raw `.sens` files) |
| Taskonomy building H5 and MoGe normals | `taskonomy` repacks the normals. Use `build_taskonomy_covis` for the visibility graph. |
| Existing scenes needing overlap graphs | `build_h5_streaming_covis` or `build_streaming_covis_sidecars` |

MegaDepth-X requires [existing native H5](../../wm_common/data/loaders/megadepth_x_h5.py) and the corresponding overlap files. It has no raw converter here. For training, follow the [multi-view recipe](training.md#mixtures).

</details>

<a id="sample"></a>

## Check the data pipeline on CPU

This standalone example downloads BEHAVIOR-1K and A2D2 samples, converts them and reads back one full clip per source. It needs a fresh run directory and no model weights.

```bash
python -m wm_common.datasets prepare runs/demo --demo
python -m wm_common.datasets replay runs/demo/data runs/demo/config.yaml runs/demo/plan --full-clips
```

To check your own plan, replace all three `runs/demo` paths in the second command. Replay uses Delta3R normalization by default. Add `--model worldmirror3` for WM3.

<a id="inputs-by-source"></a>

## Find your dataset

Use the key in the first column with `convert`. Follow the provider’s access and license terms. For additional decoders and COLMAP support install `python -m pip install -e ".[train-extras]"`. Scene-specific tools may still be required.

<details>
<summary>42 sources, download links and input requirements</summary>

| Source | Input for one scene |
|---|---|
| [ase](https://facebookresearch.github.io/projectaria_tools/docs/open_datasets/aria_synthetic_environments_dataset/ase_download_dataset) | 704 px room with RGB, depth and trajectory.csv |
| [midair](https://midair.ulg.ac.be/download.html) | color_left/trajectory_* with depth and sensor_records.hdf5 beside color_left |
| [tartanair](https://huggingface.co/datasets/theairlabcmu/tartanair/tree/main/abandonedfactory/Easy) | P000 with image_left, depth_left and pose_left.txt |
| [tartanair_v2](https://huggingface.co/datasets/theairlabcmu/tartanair2/tree/main/AbandonedCable/Data_easy) | P000 with matching images, depth and poses, `--camera lcam_front` |
| [tartanground](https://huggingface.co/datasets/theairlabcmu/TartanGround/tree/main/AbandonedCable/Data_diff/P1000) | P1000 with images, depth and poses for all six directions |
| [kitti360](https://www.cvlibs.net/datasets/kitti-360/download.php) | data_poses/DRIVE with corresponding data_2d_raw and Velodyne scans |
| [adt](https://facebookresearch.github.io/projectaria_tools/docs/open_datasets/aria_digital_twin_dataset/dataset_download) | RGB and depth VRS, metadata, calibration and poses |
| [bedlam](https://bedlam.is.tue.mpg.de/) | PNG sequence with matching EXR depth and camera files |
| [behavior1k](https://huggingface.co/datasets/behavior-1k/2025-challenge-demos) | Episode Parquet and matching head RGB and depth videos |
| [blendedmvs](https://github.com/YoYo000/BlendedMVS) | BlendedMVS+ scene with images, cameras and depths |
| [matrixcity](https://github.com/city-super/MatrixCity) | Block with transforms_train.json, RGB and depth folders |
| [mvs_synth](https://huggingface.co/datasets/phuang17/MVS-Synth) | GTAV_1080/0079 with images, poses and depths |
| [scenenet](https://www.imperial.ac.uk/dyson-robotics-lab/downloads/scenenet-rgb-d-software/) | Training sequence and matching trajectory protobuf |
| [vkitti2](https://europe.naverlabs.com/research/computer-vision/proxy-virtual-worlds-vkitti-2/) | Scene01/overcast with RGB, depth and camera text files |
| [xperience](https://huggingface.co/datasets/ropedia-ai/xperience-10m) | One episode with stereo_left.mp4 and annotation.hdf5 |
| [holo360d](https://huggingface.co/datasets/ouou123/Holo360D/tree/main/train) | Scene with rgb, depth/mesh_depth, mask and poses |
| [panocarla](https://huggingface.co/datasets/Soon122/PanoCARLA) | PVDepth H5 with rgb, depth, poses and seg |
| [rawmantic](https://github.com/Rawmantic/Dataset3D#download) | Dataset3D trajectory with left RGB, depth and poses |
| [scannet](https://github.com/ScanNet/ScanNet#scannet-data) | One training scene’s .sens file |
| [scannetpp_dslr](https://scannetpp.mlsg.cit.tum.de/) | Aligned mesh, DSLR resized_images and COLMAP calibration |
| [scannetpp_dslr_iphone](https://scannetpp.mlsg.cit.tum.de/) | Same scene plus iPhone rgb.mkv and calibration, `--camera iphone` |
| [hypersim](https://github.com/apple-aiml-research/ml-hypersim) | _detail/cam_00 with RGB previews, distance HDF5 and metadata |
| [pointodyssey](https://github.com/y-zheng18/point_odyssey) | Training scene with anno.npz, rgbs and depths |
| [spring](https://spring-benchmark.org/) | Left images, left disparity and camera data for one training scene |
| [wildrgbd](https://github.com/wildrgbd/wildrgbd) | Scene folder with metadata, camera poses, RGB and depth |
| [co3d](https://github.com/facebookresearch/co3d) | CO3Dv2 category annotations and sequence frames |
| [gtasfm](https://github.com/HKUST-Aerial-Robotics/Flow-Motion-Depth) | One training HDF5 with per-frame data |
| [omnigame](https://huggingface.co/datasets/InternRobotics/OmniWorld/tree/main/annotations/OmniWorld-Game) | Matching RGB, depth and metadata archives for one split |
| [droid](https://droid-dataset.github.io/droid/the-droid-dataset) | Trajectory H5 and MP4 with matching OmniWorld stereo depth and camera info, `--camera SERIAL` |
| [ddad](https://github.com/TRI-ML/packnet-sfm) | Scene with JSON, calibration and scans, `--camera CAMERA_01` |
| [pandaset](https://github.com/scaleapi/pandaset-devkit) | One drive with cameras, LiDAR and calibration |
| [card](https://huggingface.co/datasets/CARD-Data/CARD-Germany-Batch1) | Drive with img/cam_1, agg_depth/cam_1 and trajectory JSON |
| [kitscenes](https://huggingface.co/datasets/KIT-MRT/KITScenes-Multimodal) | Legacy v1.0.1 scenario with poses and calibration. Install the KITScenes v1 Python SDK separately for raw conversion. |
| [waymo_v2](https://waymo.com/open/data/perception/) | camera_image/SEGMENT.parquet plus camera_calibration, lidar_calibration, lidar and lidar_pose |
| [uavscenes](https://huggingface.co/datasets/sijieaaa/UAVScenes) | CAM, LIDAR, sampleinfos_interpolated.json and [calibration](https://github.com/sijieaaa/UAVScenes/blob/main/calibration_results.py) |
| [a2d2](https://a2d2-dataset.github.io/) | Front-center camera, LiDAR and calibration, `--estimate-poses` |
| [dsec](https://dsec.ifi.uzh.ch/dsec-datasets/download/) | Rectified left images, disparity and calibration, `--estimate-poses` |
| [mapfree](https://nianticspatial.com/research/map-free/dataset) | seq1 with intrinsics.txt and poses.txt in its parent. Supply 67 images for 64 frames. |
| [dl3dv](https://huggingface.co/datasets/DL3DV/DL3DV-ALL-4K) | Scene images and transforms.json |
| [gauuscene](https://saliteta.github.io/CUHKSZ_SMBU/) | Images and matching sparse/0 model |
| [mill19](https://github.com/cmusatyalab/mega-nerf) | Building or Rubble train/rgbs and [CityGaussian](https://github.com/Linketic/CityGaussian/blob/main/doc/data_preparation.md) training model |
| [urbanscene3d](https://github.com/Linxius/UrbanScene3D) | Residence or Sci-Art V1 photos, Mega-NeRF mappings and CityGaussian training model |

</details>
