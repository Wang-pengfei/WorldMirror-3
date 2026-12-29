import os.path as osp
import numpy as np

from worldmirror3.datasets.common.multiview_dataset import MultiViewDataset


# Pool size of the pre-built base cache file (megadepth_sets_64.npz)
_BASE_POOL_SIZE = 64


class MegaDepth_Multi(MultiViewDataset):
    def __init__(self, *args, ROOT, edge_mask_rtol=0.01, nvs_sample=True, **kwargs):
        self.ROOT = ROOT
        self.nvs_sample = nvs_sample
        self.edge_mask_rtol = float(edge_mask_rtol)
        super().__init__(*args, **kwargs)
        self._load_data(self.split)
        self.is_metric = False
        if self.split is None:
            pass
        elif self.split == "train":
            self.select_scene(("0015", "0022"), opposite=True)
        elif self.split == "val" or self.split == "test":
            self.select_scene(("0015", "0022"))
        else:
            raise ValueError(f"bad {self.split=}")

    # ------------------------------------------------------------------
    # Data loading / cache generation
    # ------------------------------------------------------------------

    def _load_data(self, split):
        """
        Load or generate a num_views-specific sets cache.

        Cache file: megadepth_sets_{num_views}.npz
          - scenes : (S,)       str  — scene name strings
          - images : (I,)       str  — image path strings
          - sets   : (N, 1+num_views) int64
              col  0      : scene index into `scenes`
              cols 1:     : num_views image indices into `images`

        When num_views == 64 the existing megadepth_sets_64.npz is reused
        directly (object-dtype layout; handled transparently).
        """
        num_views  = self.num_views
        base_file  = osp.join(self.ROOT, "megadepth_sets_64.npz")
        cache_file = osp.join(self.ROOT, f"megadepth_sets_{num_views}.npz")

        # Re-use the pre-existing base file when num_views matches it
        if num_views == _BASE_POOL_SIZE:
            cache_file = base_file

        if osp.exists(cache_file):
            print(f"[MegaDepth] Loading {num_views}-view cache: {cache_file}")
            with np.load(cache_file, allow_pickle=True) as data:
                self.all_scenes = data["scenes"]
                self.all_images = data["images"]
                self.sets       = data["sets"]
        else:
            print(
                f"[MegaDepth] {cache_file!r} not found; "
                f"generating from base cache {base_file!r} …"
            )
            with np.load(base_file, allow_pickle=True) as data:
                self.all_scenes = data["scenes"]
                self.all_images = data["images"]
                base_sets       = data["sets"]
            self.sets = self._build_sets(base_sets, num_views)
            np.savez(
                cache_file,
                scenes=self.all_scenes,
                images=self.all_images,
                sets=self.sets,
            )
            print(f"[MegaDepth] Saved {num_views}-view cache → {cache_file}")

    @staticmethod
    def _build_sets(base_sets, num_views):
        """
        Build a (N, 1+num_views) int64 array from the (N, 128) base sets.

        Base sets layout (object dtype, each row 128 elements):
          [0]      : scene_id
          [1:65]   : 64 image indices (candidate pool)
          [65:128] : 63 overlap scores — score[k] is the overlap between
                     pool[0] and pool[k+1] for k in 0..62

        Output layout:
          [0]            : scene_id (int64)
          [1:1+num_views]: selected image indices (int64)

        A fixed RNG seed is used so the cache is reproducible across runs.
        """
        rng = np.random.default_rng(42)
        n   = len(base_sets)
        out = np.empty((n, 1 + num_views), dtype=np.int64)

        # For num_views > 64 build a per-scene expanded pool by collecting
        # every image index that appears in any set belonging to that scene.
        if num_views > _BASE_POOL_SIZE:
            scene_pool: dict[int, set] = {}
            for row in base_sets:
                sid = int(row[0])
                for idx in row[1: _BASE_POOL_SIZE + 1]:
                    scene_pool.setdefault(sid, set()).add(int(idx))
            scene_pool_np = {
                sid: np.array(sorted(v), dtype=np.int64)
                for sid, v in scene_pool.items()
            }

        for i in range(n):
            row  = base_sets[i]
            sid  = int(row[0])
            pool = np.array(row[1: _BASE_POOL_SIZE + 1], dtype=np.int64)   # 64 indices

            if num_views <= _BASE_POOL_SIZE:
                # Build per-image sampling weights from stored overlap scores.
                # scores[k] = overlap(pool[0], pool[k+1]) for k in 0..62;
                # pool[0] (anchor) gets weight 1.0 by default.
                raw_sc  = np.array(row[65:128], dtype=np.float64)           # 63 scores
                weights = np.ones(_BASE_POOL_SIZE, dtype=np.float64)
                weights[1:64] = raw_sc           # positions 1..63 of the 64-entry pool
                weights = np.clip(weights, 1e-9, None)
                probs   = weights / weights.sum()
                selected = rng.choice(pool, size=num_views, replace=False, p=probs)

            else:
                # Use the full scene pool; fall back to replacement if too small.
                full_pool = scene_pool_np.get(sid, pool)
                replace   = len(full_pool) < num_views
                selected  = rng.choice(full_pool, size=num_views, replace=replace)

            out[i, 0]  = sid
            out[i, 1:] = selected

        return out

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self):
        return len(self.sets)

    def get_image_num(self):
        return len(self.all_images)

    def get_stats(self):
        return f"{len(self)} groups from {len(self.all_scenes)} scenes"

    def select_scene(self, scene, *instances, opposite=False):
        scenes   = (scene,) if isinstance(scene, str) else tuple(scene)
        scene_id = [s.startswith(scenes) for s in self.all_scenes]
        assert any(scene_id), "no scene found"
        # Cast to int64 to handle both the old object-dtype and new int64 sets
        valid = np.in1d(
            np.array(self.sets[:, 0], dtype=np.int64),
            np.nonzero(scene_id)[0],
        )
        if instances:
            raise NotImplementedError("selecting instances not implemented")
        if opposite:
            valid = ~valid
        assert valid.any()
        self.sets = self.sets[valid]
