"""H5-backed Matterport3D (MP3D) multi-view loader.

Drop-in replacement for ``MP3D_Multi`` when scenes have
been packed by ``python -m wm_common.datasets multiview mp3d``.

MP3D uses OVERLAP-GRAPH sampling (not Pattern A): a global ``images`` list of
(scene, local_idx, basename), per-scene ``scene_img_list`` (global ids) and
``overlaps`` (the per-scene overlap.npy stored as H5 dataset 'overlap'). The
overlap-weighted view selection in _fetch_views is reproduced verbatim.

Schema: h5_common standard + MoGe normal (normal_source="moge") + 'overlap'.
depth f16 (metres, ~isfinite->0 at pack). is_metric=True. dataset="mp3d".
"""
import os
import os.path as osp
import pickle

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
from wm_common.data.storage.frames import FrameReader

from worldmirror3.datasets.common.h5.scene_capacity import (
    unique_first_balanced_pad,
)
from worldmirror3.datasets.common.io_utils import save_metadata_pickle
from worldmirror3.datasets.common.multiview_dataset import MultiViewDataset
from wm_common.data.storage.handles import H5FileCache


class MP3D_H5_Multi(MultiViewDataset):
    """H5-backed MP3D.  Drop-in replacement for MP3D_Multi."""

    CACHE_VERSION = 1

    def __init__(self, *args, ROOT, video=False, max_interval=5, nvs_sample=True, **kwargs):
        self.ROOT = ROOT
        self.video = video
        self.max_interval = max_interval
        self.nvs_sample = nvs_sample
        self.is_metric = True
        super().__init__(*args, **kwargs)
        self._load_data()
        self._h5_cache = None

    def _cache_path(self):
        nv = "" if self.num_views <= 24 else f"_{self.num_views}views"
        return osp.join(self.ROOT, f"cached_metadata_mp3d_h5_v{self.CACHE_VERSION}{nv}.pkl")

    def _scan_scenes(self):
        return sorted(
            f[:-3] for f in os.listdir(self.ROOT)
            if f.endswith(".h5") and not f.startswith("cached_metadata_")
        )

    def _load_data(self):
        cache_file = self._cache_path()
        if osp.exists(cache_file):
            print(f"[MP3D_H5] Loading cached metadata from {cache_file}")
            with open(cache_file, "rb") as fh:
                d = pickle.load(fh)
            self.scenes = d["scenes"]
            self.scene_img_list = d["scene_img_list"]
            self.images = d["images"]
            self.overlaps = d["overlaps"]
            return

        scenes = self._scan_scenes()
        offset = 0
        scene_img_list = {}
        images = []
        overlaps = {}
        kept = []
        for scene in scenes:
            h5p = osp.join(self.ROOT, scene + ".h5")
            try:
                with h5py.File(h5p, "r", locking=False) as f:
                    basenames = [x.decode("utf-8") if isinstance(x, bytes) else str(x)
                                 for x in f["frame_names"][:]]
                    overlap = f["overlap"][:].astype(np.float32)
            except Exception as e:
                print(f"[MP3D_H5] skip {h5p}: {e}")
                continue
            num_imgs = len(basenames)
            images.extend([(scene, i, bn) for i, bn in enumerate(basenames)])
            scene_img_list[scene] = np.arange(num_imgs, dtype=np.int64) + offset
            overlaps[scene] = overlap
            offset += num_imgs
            kept.append(scene)

        self.scenes = kept
        self.scene_img_list = scene_img_list
        self.images = images
        self.overlaps = overlaps
        save_metadata_pickle(cache_file, dict(
            scenes=self.scenes, scene_img_list=self.scene_img_list,
            images=self.images, overlaps=self.overlaps,
        ))

    def __len__(self):
        return len(self.images)

    def get_image_num(self):
        return len(self.images)

    def _get_h5(self, scene):
        if self._h5_cache is None:
            self._h5_cache = H5FileCache(max_open=8, libver="latest", swmr=False)
        return self._h5_cache.get(osp.join(self.ROOT, scene + ".h5"))

    def _valid_overlap_rows(self, scene, img_idx):
        overlap = self.overlaps[scene]
        rows = overlap[overlap[:, 0] == int(img_idx)]
        rows = rows[(rows[:, 2] > 0.01) & (rows[:, 2] < 1)]
        if len(rows) <= 1:
            return rows
        # Defensive de-duplication: sampling rows without replacement is not
        # enough when a malformed overlap table contains the same destination
        # more than once. Keep its strongest score.
        best = {}
        for row in rows:
            dst = int(row[1])
            if dst not in best or float(row[2]) > float(best[dst][2]):
                best[dst] = row
        return np.asarray(list(best.values()), dtype=rows.dtype)

    def _build_anchor_neighbor_index(self):
        """Build one sorted global-anchor index keyed by valid edge count."""
        counts_global = np.zeros(len(self.images), dtype=np.int32)
        for scene in self.scenes:
            overlap = self.overlaps[scene]
            valid = (overlap[:, 2] > 0.01) & (overlap[:, 2] < 1)
            src = overlap[valid, 0].astype(np.int64, copy=False)
            scene_ids = np.asarray(self.scene_img_list[scene], dtype=np.int64)
            if src.size == 0 or scene_ids.size == 0:
                continue
            dst = overlap[valid, 1].astype(np.int64, copy=False)
            unique_edges = np.unique(np.stack([src, dst], axis=1), axis=0)
            counts = np.bincount(
                unique_edges[:, 0], minlength=len(scene_ids)
            )
            counts_global[scene_ids] = counts[: len(scene_ids)]
        order = np.argsort(counts_global, kind="stable")
        self._anchor_order = order.astype(np.int64, copy=False)
        self._anchor_counts_sorted = counts_global[order]

    def _eligible_anchor_indices(self, min_neighbors):
        """Global image ids with at least ``min_neighbors`` valid overlap edges.

        The old loader repeatedly drew random global ids until one happened to
        satisfy the requested view count. For 320 views only a tiny fraction of
        MP3D anchors qualify, so that loop could take thousands of iterations
        and had no termination bound. The sorted count index is built once per
        worker, then queried in logarithmic time for every dynamic view count.
        """
        min_neighbors = int(min_neighbors)
        if getattr(self, "_anchor_order", None) is None:
            self._build_anchor_neighbor_index()
        start = int(
            np.searchsorted(
                self._anchor_counts_sorted, min_neighbors, side="left"
            )
        )
        return self._anchor_order[start:]

    def _select_anchor(self, idx, rng, min_neighbors):
        """Return a qualifying anchor and its filtered overlap rows."""
        idx = int(idx)
        scene, img_idx, _ = self.images[idx]
        overlap_sel = self._valid_overlap_rows(scene, img_idx)
        if len(overlap_sel) >= min_neighbors:
            return idx, scene, img_idx, overlap_sel

        eligible = self._eligible_anchor_indices(min_neighbors)
        if eligible.size == 0:
            raise RuntimeError(
                "MP3D has no overlap anchor with at least "
                f"{min_neighbors} valid neighbours for the requested sample"
            )
        idx = int(eligible[int(rng.integers(0, len(eligible)))])
        scene, img_idx, _ = self.images[idx]
        overlap_sel = self._valid_overlap_rows(scene, img_idx)
        if len(overlap_sel) < min_neighbors:
            raise RuntimeError(
                "MP3D eligible-anchor cache is inconsistent: "
                f"idx={idx}, neighbors={len(overlap_sel)}, required={min_neighbors}"
            )
        return idx, scene, img_idx, overlap_sel

    def _fetch_views(self, idx, resolution, rng, num_views, attempts=0):
        num_unique = min(num_views, max(num_views // 3, 3)) if self.allow_repeat else num_views
        if num_unique > 1:
            idx, scene, img_idx, overlap_sel = self._select_anchor(idx, rng, num_unique - 1)
            ref_id = self.scene_img_list[scene][img_idx]
            ids = self.scene_img_list[scene][overlap_sel[:, 1].astype(np.int64)]
            weights = overlap_sel[:, 2] ** 4
            weights = weights / np.sum(weights)
            if getattr(self, "_tiered_sampling_mode", None) is None:
                if self.allow_repeat:
                    image_idxs = rng.choice(ids, num_views - 1, replace=True, p=weights)
                else:
                    # Keep the rest of the weighted order as a reserve for invalid views.
                    image_idxs = ids[rng.choice(len(ids), len(ids), replace=False, p=weights)]
            else:
                unique_needed = min(num_views - 1, len(ids))
                unique_image_idxs = rng.choice(
                    ids,
                    unique_needed,
                    replace=False,
                    p=weights,
                )
                if unique_needed < num_views - 1:
                    if getattr(self, "_strict_no_repeat", False):
                        raise RuntimeError(
                            f"strict_n found only {unique_needed + 1} unique "
                            f"MP3D views for N={num_views}"
                        )
                    image_idxs = unique_first_balanced_pad(
                        unique_image_idxs, num_views - 1
                    )
                else:
                    image_idxs = unique_image_idxs
            if self.video:
                image_idxs = sorted(image_idxs)
                ordered_video = True
            else:
                ordered_video = False
            image_idxs = np.concatenate([[ref_id], image_idxs])
        else:
            scene, img_idx, _ = self.images[idx]
            ref_id = self.scene_img_list[scene][img_idx]
            image_idxs = [ref_id]
            ordered_video = False

        use_moge = bool(getattr(self, "normal_enhancement", False))
        views = []
        for view_idx in image_idxs:
            scene, local_idx, basename = self.images[view_idx]
            scene_dir = osp.join(self.ROOT, scene)
            f = self._get_h5(scene)

            rgb_image, depthmap, normal = FrameReader(f, normals=use_moge).read(local_idx)
            intrinsics = f["intrinsics"][local_idx].astype(np.float32)
            camera_pose = f["poses"][local_idx].astype(np.float32)

            rgb_image, depthmap, intrinsics, normal = self._apply_crop_and_resize(
                rgb_image, depthmap, intrinsics, resolution, rng=rng, info=int(view_idx),
                normalmap=normal,
            )

            num_valid = (depthmap > 0.0).sum()
            if num_valid == 0 or (not np.isfinite(camera_pose).all()):
                continue

            rgb_path = osp.join(scene_dir, "rgb", basename + ".png")
            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap.astype(np.float32),
                    normals=normal,
                    camera_poses=camera_pose.astype(np.float32),
                    camera_intrs=intrinsics.astype(np.float32),
                    dataset="mp3d",
                    label=scene + "_" + rgb_path,
                    instance=rgb_path,
                    is_metric=self.is_metric,
                    is_video=ordered_video,
                    nvs_sample=self.nvs_sample,
                    scale_norm=True,
                    cam_align=True,
                )
            )
            if len(views) == num_views:
                break
        if len(views) < num_views:
            if attempts >= 5:
                raise RuntimeError(f"No usable views in {type(self).__name__} at index {idx}")
            return self._fetch_views(int(rng.integers(len(self))), resolution, rng, num_views, attempts + 1)
        return views

    def __del__(self):
        try:
            if getattr(self, "_h5_cache", None) is not None:
                self._h5_cache.close_all()
        except Exception:
            pass
