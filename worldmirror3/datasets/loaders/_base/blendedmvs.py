import numpy as np
import os

from worldmirror3.datasets.common.multiview_dataset import MultiViewDataset
import h5py


class BlendedMVS_Multi(MultiViewDataset):
    """Dataset of outdoor street scenes, 5 images each time"""

    def __init__(self, *args, ROOT, video=False, split=None, nvs_sample=True, edge_mask_rtol=0.1, **kwargs):
        self.ROOT = ROOT
        self.video = video
        self.nvs_sample = nvs_sample
        self.is_metric = False
        self.edge_mask_rtol = float(edge_mask_rtol)
        super().__init__(*args, **kwargs)
        # assert split is None
        self.split = split
        self._load_data()

    def _load_data(self):
        self.data_dict = self.read_h5_file(os.path.join(self.ROOT, "new_overlap.h5"))
        self.num_imgs = sum(
            [len(self.data_dict[s]["basenames"]) for s in self.data_dict.keys()]
        )
        self.num_scenes = len(self.data_dict.keys())
        self.invalid_scenes = []
        self.is_reachable_cache = {scene: {} for scene in self.data_dict.keys()}

    def read_h5_file(self, h5_file_path):
        data_dict = {}
        self.all_ref_imgs = []
        with h5py.File(h5_file_path, "r") as f:
            for scene_dir in f.keys():
                if self._is_scene_skipped(scene_dir):
                    continue
                group = f[scene_dir]
                basenames = group["basenames"][:]
                indices = group["indices"][:]
                values = group["values"][:]
                shape = group.attrs["shape"]
                # Reconstruct the sparse matrix
                score_matrix = np.zeros(shape, dtype=np.float32)
                score_matrix[indices[0], indices[1]] = values
                data_dict[scene_dir] = {
                    "basenames": basenames,
                    "score_matrix": self.build_adjacency_list(score_matrix),
                }
                self.all_ref_imgs.extend(
                    [(scene_dir, b) for b in range(len(basenames))]
                )
        return data_dict

    @staticmethod
    def build_adjacency_list(S, thresh=0.2):
        adjacency_list = [[] for _ in range(len(S))]
        S = S - thresh
        S[S < 0] = 0
        rows, cols = np.nonzero(S)
        for i, j in zip(rows, cols):
            adjacency_list[i].append((j, S[i][j]))
        return adjacency_list

    @staticmethod
    def is_reachable(adjacency_list, start_index, k):
        visited = set()
        stack = [start_index]
        while stack and len(visited) < k:
            node = stack.pop()
            if node not in visited:
                visited.add(node)
                for neighbor in adjacency_list[node]:
                    if neighbor[0] not in visited:
                        stack.append(neighbor[0])
        return len(visited) >= k

    def _normalize_weights(self, weights):
        """Helper function to safely normalize weights for probability sampling."""
        if not weights:
            return None

        weights = np.array(weights, dtype=np.float64)
        total = weights.sum()

        # Use weighted sampling if weights are valid, otherwise uniform
        if total > 0 and np.isfinite(total):
            return weights / total
        else:
            return None  # numpy will use uniform distribution

    def _get_shuffled_neighbors(self, adjacency_list, node_index, rng):
        """Helper function to get shuffled neighbors with proper weight handling."""
        neighbors = adjacency_list[node_index]
        if not neighbors:
            return []

        neighbor_idxs = [n[0] for n in neighbors]
        neighbor_weights = [n[1] for n in neighbors]

        probs = self._normalize_weights(neighbor_weights)

        return rng.choice(
            neighbor_idxs,
            size=len(neighbor_idxs),
            replace=False,
            p=probs,
        ).tolist()

    def random_sequence_no_revisit_with_backtracking(
        self, adjacency_list, k, start_index, rng: np.random.Generator, max_loops: int = 100
    ):
        path = [start_index]
        visited = set([start_index])
        neighbor_iterators = []

        # Initialize the iterator for the start index
        shuffled_neighbors = self._get_shuffled_neighbors(
            adjacency_list, start_index, rng
        )
        neighbor_iterators.append(iter(shuffled_neighbors))

        loop_count = 0
        while len(path) < k:
            loop_count += 1
            if loop_count > max_loops:
                print("blendmvs neighbor searching failed, skip!")
                return None

            if not neighbor_iterators:
                # No possible sequence
                return None

            current_iterator = neighbor_iterators[-1]
            try:
                next_index = next(current_iterator)
                if next_index not in visited:
                    path.append(next_index)
                    visited.add(next_index)

                    # Prepare iterator for the next node
                    shuffled_neighbors = self._get_shuffled_neighbors(
                        adjacency_list, next_index, rng
                    )
                    neighbor_iterators.append(iter(shuffled_neighbors))
            except StopIteration:
                # No more neighbors to try at this node, backtrack
                neighbor_iterators.pop()
                if path:  # Safety check to avoid popping from empty list
                    visited.remove(path.pop())

        return path

    def random_sequence_with_optional_repeats(
        self,
        adjacency_list,
        k,
        start_index,
        rng: np.random.Generator,
        max_k=None,
        max_attempts=100,
    ):
        if max_k is None:
            max_k = k
        if getattr(self, "_tiered_sampling_mode", None) is None:
            path = [start_index]
            visited = {start_index}
            current_index = start_index
            attempts = 0
            while len(path) < max_k and attempts < max_attempts:
                attempts += 1
                neighbors = adjacency_list[current_index]
                neighbor_idxs = [n[0] for n in neighbors]
                neighbor_weights = [n[1] for n in neighbors]
                if not neighbor_idxs:
                    break
                unvisited_neighbors = [
                    (idx, weight)
                    for idx, weight in zip(
                        neighbor_idxs, neighbor_weights
                    )
                    if idx not in visited
                ]
                if unvisited_neighbors:
                    unvisited_idxs = [
                        idx for idx, _ in unvisited_neighbors
                    ]
                    probabilities = self._normalize_weights(
                        [weight for _, weight in unvisited_neighbors]
                    )
                    next_index = rng.choice(
                        unvisited_idxs, p=probabilities
                    )
                    visited.add(next_index)
                else:
                    probabilities = self._normalize_weights(
                        neighbor_weights
                    )
                    next_index = rng.choice(
                        neighbor_idxs, p=probabilities
                    )
                path.append(next_index)
                current_index = next_index
            if len(set(path)) < k:
                return None
            while len(path) < max_k:
                path.append(rng.choice(path))
            return path

        selected = [start_index]
        selected_set = {start_index}
        frontier = {}

        def expand(node):
            for candidate, weight in adjacency_list[node]:
                candidate = int(candidate)
                weight = float(weight)
                if candidate not in selected_set and np.isfinite(weight):
                    frontier[candidate] = max(
                        weight, frontier.get(candidate, -np.inf)
                    )

        expand(start_index)
        while len(selected) < max_k and frontier:
            candidates = list(frontier)
            probabilities = self._normalize_weights(
                [frontier[candidate] for candidate in candidates]
            )
            next_index = int(rng.choice(candidates, p=probabilities))
            frontier.pop(next_index, None)
            selected.append(next_index)
            selected_set.add(next_index)
            expand(next_index)

        if len(selected) < k:
            return None
        from worldmirror3.datasets.common.h5.scene_capacity import (
            unique_first_balanced_pad,
        )

        return unique_first_balanced_pad(selected, max_k)

    def __len__(self):
        return len(self.all_ref_imgs)

    def get_image_num(self):
        return self.num_imgs

    def get_stats(self):
        return f"{len(self)} imgs from {self.num_scenes} scenes"

    def generate_sequence(
        self, scene, adj_list, num_views, start_index, rng, allow_repeat=False
    ):
        cutoff = num_views if not allow_repeat else max(num_views // 5, 3)
        if start_index in self.is_reachable_cache[scene]:
            if not self.is_reachable_cache[scene][start_index]:
                print(
                    f"Cannot reach {num_views} unique elements from index {start_index}."
                )
                return None
        else:
            self.is_reachable_cache[scene][start_index] = self.is_reachable(
                adj_list, start_index, cutoff
            )
            if not self.is_reachable_cache[scene][start_index]:
                print(
                    f"Cannot reach {num_views} unique elements from index {start_index}."
                )
                return None
        if not allow_repeat:
            sequence = self.random_sequence_no_revisit_with_backtracking(
                adj_list, cutoff, start_index, rng
            )
        else:
            sequence = self.random_sequence_with_optional_repeats(
                adj_list, cutoff, start_index, rng, max_k=num_views
            )
        if not sequence:
            self.is_reachable_cache[scene][start_index] = False
            print(f"Failed to generate a sequence without revisiting. allow_repeat: {allow_repeat}")
        return sequence

    def _get_sequential_indices(self, basenames, start_index, num_views, rng):
        """
        按视频序列的原始顺序获取视角索引。

        Args:
            basenames: 场景中所有图片的basename列表
            start_index: 起始索引
            num_views: 需要的视角数量
            rng: 随机数生成器

        Returns:
            按顺序排列的索引列表，如果无法获取足够视角则返回None
        """
        total_images = len(basenames)

        if total_images < num_views:
            return None

        # 确保起始索引有效，并且有足够的后续帧
        # 如果从start_index开始没有足够的帧，则调整起始位置
        if start_index + num_views > total_images:
            # 尝试向前调整起始位置
            start_index = max(0, total_images - num_views)

        # 按顺序获取索引
        indices = list(range(start_index, start_index + num_views))

        return indices
