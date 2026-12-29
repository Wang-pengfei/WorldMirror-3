import os.path as osp
import os
import h5py

import numpy as np

from worldmirror3.datasets.common.multiview_dataset import MultiViewDataset
from worldmirror3.datasets.common.io_utils import load_or_build_cache


class ARKitScenes_Multi(MultiViewDataset):
    def __init__(self, *args, split, ROOT, video=False, max_interval=8, nvs_sample=True, video_prob=None, fix_interval_prob=None, block_shuffle=None, **kwargs):
        self.ROOT = ROOT
        self.video = video
        self.is_metric = True
        self.max_interval = max_interval
        self.nvs_sample = nvs_sample
        self.video_prob = video_prob if video_prob is not None else (1.0 if self.video else 0.8)
        self.fix_interval_prob = fix_interval_prob if fix_interval_prob is not None else (0.9 if self.video else 0.5)
        self.block_shuffle = block_shuffle if block_shuffle is not None else 16
        super().__init__(*args, **kwargs)
        self.split = split
        if split == "train":
            self.split = "Training"
        elif split == "test":
            self.split = "Test"
        else:
            raise ValueError("")

        self.loaded_data = self._load_data(self.split)

    def _load_data(self, split):
        if self.num_views <= 24:
            cache_file = osp.join(self.ROOT, f"cached_metadata_arkitscenes_{self.split.lower()}.h5")
        else:
            cache_file = osp.join(self.ROOT, f"cached_metadata_arkitscenes_{self.split.lower()}_{self.num_views}views.h5")

        def _load(path):
            with h5py.File(path, "r") as hf:
                self.scenes = list(map(lambda x: x.decode("utf-8"), hf["scenes"][:]))
                self.sceneids = hf["sceneids"][:]
                self.id_ranges = hf["id_ranges"][:]
                self.images = list(map(lambda x: x.decode("utf-8"), hf["images"][:]))
                self.intrinsics = hf["intrinsics"][:]
                self.trajectories = hf["trajectories"][:]
                self.groups = [np.array(x, dtype=np.int64) for x in hf["groups"]]

        def _build():
            with np.load(osp.join(self.ROOT, split, "all_metadata.npz")) as data:
                self.scenes: np.ndarray = data["scenes"]
                high_res_list = np.array(
                    [
                        d
                        for d in os.listdir(
                            os.path.join(
                                self.ROOT.rstrip("/") + "_highres",
                                split if split == "Training" else "Validation",
                            )
                        )
                        if os.path.join(self.ROOT + "_highres", split, d)
                    ]
                )
                self.scenes = np.setdiff1d(self.scenes, high_res_list)
            offset = 0
            counts = []
            scenes = []
            sceneids = []
            images = []
            intrinsics = []
            trajectories = []
            groups = []
            id_ranges = []
            j = 0
            skip_count = 0
            for scene_idx, scene in enumerate(self.scenes):
                scene_dir = osp.join(self.ROOT, self.split, scene)
                with np.load(
                    osp.join(scene_dir, "new_scene_metadata.npz"), allow_pickle=True
                ) as data:
                    imgs = data["images"]
                    intrins = data["intrinsics"]
                    traj = data["trajectories"]
                    min_seq_len = (
                        self.num_views
                        if not self.allow_repeat
                        else max(self.num_views // 3, 3)
                    )
                    if len(imgs) < min_seq_len:
                        print(f"Skipping {scene}")
                        skip_count += 1
                        continue

                    collections = {}
                    assert "image_collection" in data, "Image collection not found"
                    collections["image"] = data["image_collection"]

                    num_imgs = imgs.shape[0]
                    img_groups = []
                    min_group_len = (
                        self.num_views
                        if not self.allow_repeat
                        else max(self.num_views // 3, 3)
                    )
                    for ref_id, group in collections["image"].item().items():
                        if len(group) + 1 < min_group_len:
                            continue

                        group.insert(0, (ref_id, 1.0))
                        group = [int(x[0] + offset) for x in group]
                        img_groups.append(sorted(group))

                    if len(img_groups) == 0:
                        print(f"Skipping {scene}")
                        continue

                    scenes.append(scene)
                    sceneids.extend([j] * num_imgs)
                    id_ranges.extend([(offset, offset + num_imgs) for _ in range(num_imgs)])
                    images.extend(imgs)
                    K = np.expand_dims(np.eye(3), 0).repeat(num_imgs, 0)

                    K[:, 0, 0] = [fx for _, _, fx, _, _, _ in intrins]
                    K[:, 1, 1] = [fy for _, _, _, fy, _, _ in intrins]
                    K[:, 0, 2] = [cx for _, _, _, _, cx, _ in intrins]
                    K[:, 1, 2] = [cy for _, _, _, _, _, cy in intrins]
                    intrinsics.extend(list(K))
                    trajectories.extend(list(traj))

                    groups.extend(img_groups)
                    counts.append(offset)
                    offset += num_imgs
                    j += 1

            print(f"Skipped {skip_count} scenes, skipped {skip_count / len(self.scenes) * 100:.2f}% of scenes")
            self.scenes = scenes
            self.sceneids = np.array(sceneids, dtype=np.int64)
            self.id_ranges = np.array(id_ranges, dtype=np.int64)
            self.images = images
            self.intrinsics = np.array(intrinsics, dtype=np.float32)
            self.trajectories = np.array(trajectories, dtype=np.float32)
            self.groups = [np.array(g, dtype=np.int64) for g in groups]

        def _save(tmp_path):
            vlen_i64 = h5py.vlen_dtype(np.dtype("int64"))
            with h5py.File(tmp_path, "w") as hf:
                hf.create_dataset(
                    "scenes",
                    data=np.array(self.scenes, dtype=object),
                    dtype=h5py.string_dtype(encoding="utf-8"),
                    compression="lzf",
                    chunks=True,
                )
                hf.create_dataset("sceneids", data=self.sceneids, compression="lzf", chunks=True)
                hf.create_dataset("id_ranges", data=self.id_ranges, compression="lzf", chunks=True)
                hf.create_dataset(
                    "images",
                    data=np.array(self.images, dtype=object),
                    dtype=h5py.string_dtype(encoding="utf-8"),
                    compression="lzf",
                    chunks=True,
                )
                hf.create_dataset("intrinsics", data=self.intrinsics, compression="lzf", chunks=True)
                hf.create_dataset("trajectories", data=self.trajectories, compression="lzf", chunks=True)
                ds = hf.create_dataset("groups", (len(self.groups),), dtype=vlen_i64)
                for i, arr in enumerate(self.groups):
                    ds[i] = arr

        load_or_build_cache(cache_file, _load, _build, _save, name="ARKitScenes")

    def __len__(self):
        return len(self.groups)

    def get_image_num(self):
        return len(self.images)
