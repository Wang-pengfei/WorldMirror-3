"""H5-backed MegaDepth multi-view loader (variable resolution).

Drop-in replacement for ``worldmirror3.datasets.loaders._base.megadepth.MegaDepth_Multi`` when
sequences have been packed by ``python -m wm_common.datasets multiview megadepth``.

MegaDepth uses a PRE-SAMPLED set pool (megadepth_sets_{num_views}.npz, generated
deterministically with seed 42 from _64.npz). This loader SUBCLASSES the source
so _load_data + select_scene rebuild all_scenes/all_images/sets IDENTICALLY
(the sets npz are copied into the H5 root by the packer). _fetch_views uses NO
rng for selection, so view selection is identical; only per-frame reads come from
the per-scene H5.

One H5 per "{scene}/{subscene}.h5", keyed by img name (basename incl ".jpg").
Schema: variable-resolution (rgb JPEG-95 vlen, depth f16 vlen + hw [.exr,
edge-masked], normal f16 vlen [moge]). is_metric=False. Runtime:
depth_enhancement=False, normal_enhancement (moge).
"""
import os.path as osp

import hdf5plugin  # noqa: F401
import numpy as np

from wm_common.data.storage.frames import read_frame
from worldmirror3.datasets.loaders._base.megadepth import MegaDepth_Multi
from ._base.named_frames import NamedFrames
from worldmirror3.datasets.common.h5.streaming_covis_mixin import H5StreamingCovisMixin


class MegaDepth_H5_Multi(NamedFrames, H5StreamingCovisMixin, MegaDepth_Multi):
    """H5-backed MegaDepth. Drop-in replacement for MegaDepth_Multi."""

    def __init__(self, *args, covis_dirname="covis_matrix",
                 covis_min_score=0.1, covis_score_power=2.0,
                 covis_pad_repeat=True, **kwargs):
        super().__init__(*args, **kwargs)
        self._init_streaming_covis(
            covis_dirname=covis_dirname,
            covis_min_score=covis_min_score,
            covis_score_power=covis_score_power,
            covis_pad_repeat=covis_pad_repeat,
        )
        self._inverse_frame_maps = {}
        # Source metadata contains a few scene/components that were never
        # packed to H5. Drop only their set rows so training cannot select a
        # missing file; keep all_scenes unchanged because set scene ids index it.
        scene_col = self.sets[:, 0].astype(np.int64)
        valid_scene_ids = {
            sid for sid in np.unique(scene_col)
            if self._scene_has_h5_and_covis(int(sid))
        }
        keep = np.isin(scene_col, list(valid_scene_ids))
        if not keep.all():
            self.sets = self.sets[keep]
        self._packed_scene_ids = sorted(valid_scene_ids)

    def _scene_has_h5_and_covis(self, scene_id):
        scene, subscene = str(self.all_scenes[scene_id]).split()
        rel = osp.join(scene, subscene)
        return (
            osp.isfile(osp.join(self.ROOT, rel + ".h5"))
            and osp.isfile(
                osp.join(self.ROOT, self.covis_dirname, rel + ".npz")
            )
        )

    def _inverse_frame_map(self, rel, f):
        if rel not in self._inverse_frame_maps:
            fmap = self._frame_map(rel, f)
            self._inverse_frame_maps[rel] = {i: name for name, i in fmap.items()}
        return self._inverse_frame_maps[rel]

    def _fetch_views(self, idx, resolution, rng, num_views):
        scene_id = int(self.sets[idx][0])
        scene, subscene = self.all_scenes[scene_id].split()
        rel = f"{scene}/{subscene}"
        seq_path = osp.join(self.ROOT, scene, subscene)
        f = self._get_h5(rel)
        fmap = self._frame_map(rel, f)
        anchor_local = fmap.get(
            self.all_images[int(self.sets[idx][1])]
        )
        local_ids = self._sample_h5_streaming_covis(
            rel + ".h5", num_views, rng,
            anchor_local=anchor_local,
        )
        inverse = self._inverse_frame_map(rel, f)
        selected_images = [inverse[int(i)] for i in local_ids]

        views = []
        for img in selected_images:
            li = fmap[img]
            rgb_image, depthmap, normal = read_frame(f, li)
            depthmap = np.nan_to_num(depthmap.astype(np.float32), nan=0, posinf=0, neginf=0)
            if not self.normal_enhancement:
                normal = None
            intrinsics = f["intrinsics"][li].astype(np.float32)
            camera_pose = f["poses"][li].astype(np.float32)

            rgb_image, depthmap, intrinsics, normal = self._apply_crop_and_resize(
                rgb_image, depthmap, intrinsics, resolution, rng,
                info=(seq_path, img), normalmap=normal,
            )
            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap,
                    normals=normal,
                    camera_poses=camera_pose,
                    camera_intrs=intrinsics,
                    dataset="MegaDepth",
                    label=osp.relpath(seq_path, self.ROOT),
                    is_metric=self.is_metric,
                    instance=osp.join(seq_path, img + ".jpg"),
                    is_video=False,
                    nvs_sample=self.nvs_sample,
                    scale_norm=True,
                    cam_align=True,
                )
            )
        assert len(views) == num_views
        return views
