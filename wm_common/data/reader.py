"""Decode archived packed clips and explicit frame selections."""

import hashlib
from pathlib import Path

import hdf5plugin  # noqa: F401 - register HDF5 compression filters
import numpy as np
import torch

from wm_common.data.storage.frames import FrameReader, read_temporal
from wm_common.data.storage.handles import open_readonly
from wm_common.utils.depth import depth_edge

from .augment import color_transform, crop, crop_offsets, kitti_rotation
from .camera_rotation import build_rotation_map, rotate_camera_view
from .sampling import SOURCES, SceneIndex
from .schema import Selection
from .projection import unproject_sequence
from .plan import Slot
from .registry import REGISTRY, canonical
from .storage.schema import LEGACY_DIRECT, check_source, identify, rgb_field


def mask_depth_edges(depth, threshold):
    depth[depth_edge(depth, threshold)] = 0


class ClipDecoder:
    """Decode explicit slots without the original sampler or scene index."""

    def __init__(self, seed=0, *, native_frames=True, sparse_resize=True):
        self.sparse_resize = sparse_resize
        self.native_frames = native_frames
        self.depth_normals = None
        self.seed = seed
        self.augment = color_transform()

    def read_slot(self, plan, slot, root, policy=None):
        sel = slot.selection
        if sel is None:
            raise ValueError("Resolve scene indices before replay")
        if policy is not None and slot.mode != policy.selection:
            raise ValueError(f"{sel.source}/{sel.scene}: incompatible selection policy")
        root = Path(root).resolve()
        path = (root / sel.scene).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Scene outside dataset root")
        label = REGISTRY[canonical(sel.source)].label or sel.source
        seed = sel.seed if slot.color_seed is None else slot.color_seed
        selected = path, slot.stream, sel.indices, label, seed - self.seed
        reference = dict(selection_seed=sel.seed, ref_width=slot.ref_width, ref_height=slot.ref_height)
        replay = None
        if slot.digest is not None:
            replay = f"{plan.step}-{sel.dp_slot}"
            reference["selection_digest"] = slot.digest.encode()
        size = dict(width=plan.width, height=plan.height)
        return self.decode(selected, reference, size, plan.views, replay_slot=replay,
                           policy=policy, source_name=canonical(sel.source))

    def decode(self, selected, selection, row, take, *, replay_slot=None, policy=None, source_name=None):
        path, key, rows, label, mapped = selected
        seed = int(selection["selection_seed"])
        size = np.array([row["width"], row["height"]], dtype=int)
        source = source_name or SOURCES[int(selection["dataset_id"])][0]
        required = policy.required_inputs if policy else {"depth", "camera", "normals"}
        need_normals = bool(required & {"normals", "enhanced_normals"})
        need_depth = "depth" in required or (need_normals and source == "midair")
        need_points = policy is None or policy.needs_points
        augment = policy is None or policy.augment
        offsets = crop_offsets(size, seed, take) if augment else [0] * take
        kitti = label == "KITTI360"
        frames = []
        with open_readonly(path) as file:
            if policy is None:
                check_source(file, source)
            else:
                identify(file, source)
            group = file[key] if key else file
            native = self.native_frames and not file.attrs.get("rgbd_schema")
            rgb_key = rgb_field(group, training=native)
            if len(rows) == 0 or min(rows) < 0 or max(rows) >= len(group[rgb_key]):
                raise ValueError(f"{source}: frame outside scene in {path}")
            if "camera" in required and "poses" not in group:
                raise ValueError(f"{source}: missing poses in {path}")
            estimate = native and source == "blendedmvs" and need_normals
            if estimate and self.depth_normals is None:
                from .depth_normals import Depth2Normal

                self.depth_normals = Depth2Normal()
            try:
                reader = FrameReader(group, normals=need_normals and not estimate, depth=need_depth or estimate, rgb_key=rgb_key)
            except KeyError as exc:
                raise ValueError(f"{source}: missing depth in {path}") from exc
            if need_normals and not estimate and reader.normal is None:
                raise ValueError(f"Missing normals in {path}")
            if "enhanced_normals" in required and not reader.enhanced:
                raise ValueError(f"{source}: no enhanced normals in {path}")
            intrinsics = group.get("intrinsics")
            poses = group["poses"] if "camera" in required else None
            if intrinsics is None and poses is not None:
                raise ValueError(f"{source}: missing intrinsics in {path}")
            sparse = kitti and group.attrs.get("depth_source") == "velodyne"
            enhanced_normal = reader.enhanced
            rotation = kitti_rotation(file, seed) if kitti and augment else None
            maps = {}
            mask_background = source in ("co3d", "wildrgbd") and np.random.default_rng([seed, 2]).random() < 0.1
            for i, delta in zip(rows[:take], offsets, strict=True):
                encoded = np.asarray(reader.rgb[i], dtype=np.uint8)
                if (
                    not frames
                    and replay_slot is not None
                    and hashlib.sha256(encoded.tobytes()).hexdigest()
                    != selection["selection_digest"].decode()
                ):
                    raise ValueError(f"Selection mismatch at {replay_slot} in {path}")
                if native:
                    rgb, depth, normal = read_temporal(
                        reader, source, i, encoded=encoded, mask_background=mask_background
                    )
                else:
                    rgb, depth, normal = reader.read(i, encoded=encoded, midair=source == "midair", legacy=True)
                if (
                    not frames
                    and replay_slot is not None
                    and rgb.shape[:2] != (selection["ref_height"], selection["ref_width"])
                ):
                    raise ValueError(f"Reference dimensions disagree in {path}")
                if not native and depth is not None and source != "midair":
                    np.nan_to_num(depth, copy=False, posinf=0, neginf=0)
                if not native and kitti and depth is not None:
                    if not sparse:
                        mask_depth_edges(depth, 0.05)
                    depth[depth > 80] = 0
                if intrinsics is None:
                    h, w = rgb.shape[:2]
                    k = np.array([[1, 0, w / 2], [0, 1, h / 2], [0, 0, 1]], np.float32)
                else:
                    k = intrinsics[i].astype(np.float32)
                if estimate:
                    normal = self.depth_normals.from_frame(depth, k)
                pose = poses[i].astype(np.float32) if poses is not None else None
                if rotation is not None:
                    token = k.tobytes()
                    if token not in maps:
                        maps[token] = build_rotation_map(k, rgb.shape[:2], rotation)
                    rgb, depth, k, pose, normal, _ = rotate_camera_view(
                        rgb, depth, k, pose if pose is not None else np.eye(4), normal,
                        rotation, prepared_map=maps[token]
                    )
                if poses is not None and (policy is None or policy.coordinates == "first"):
                    if not frames:
                        origin = np.linalg.inv(pose)
                    pose = origin @ pose
                image, z, k, normal = crop(
                    rgb, depth, k, normal, size, delta,
                    sparse_depth=self.sparse_resize and source in ("gauuscene", "mill19", "urbanscene3d"),
                )
                frames.append((image, z, k, normal, pose if poses is not None else None))

        image, z, k, normal, pose = [
            np.stack(items) if items[0] is not None else None for items in zip(*frames)
        ]
        if not all(np.isfinite(x).all() for x in (k, normal, pose, z) if x is not None):
            raise ValueError(f"Nonfinite geometry at {replay_slot} in {path}")
        result = {}
        if "depth" in required:
            result.update(depthmap=z, valid_mask=z > 0)
        if poses is not None:
            result.update(camera_intrs=k, camera_poses=pose)
        if need_points:
            result["pts3d"] = unproject_sequence(z, k, pose)
        if normal is not None:
            result["normals"] = normal
            result["valid_mask_from_enhanced_normal"] = (
                np.linalg.norm(normal, axis=-1) > 0 if enhanced_normal
                else np.zeros(normal.shape[:-1], dtype=bool)
            )
        images = torch.from_numpy(image).permute(0, 3, 1, 2).contiguous().float().div_(255)
        if augment:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(self.seed + mapped)
                images = self.augment(images)
        clip = {name: torch.from_numpy(value)[None] for name, value in result.items()}
        clip.update(img=images[None], dataset=[[label]] * take)
        return clip


class H5Reader(ClipDecoder):
    def __init__(self, root, config):
        self.index = SceneIndex(root, config)
        self.dp = config.get("data_parallel_world_size", 2)
        super().__init__(config["seed"], native_frames=config.get("native_frames", False),
                         sparse_resize=config.get("sparse_resize", False))

    def check_steps(self, plan, start, stop, smoke, rank=None):
        steps, samples = plan
        for step in range(start, stop):
            row = steps[step]
            offset = int(row["sample_start"])
            local = int(row["samples_per_dp"])
            if rank is not None:
                offset += rank * local
            count = 1 if smoke else local * (self.dp if rank is None else 1)
            for source in samples["dataset_id"][offset : offset + count]:
                if source not in SOURCES or (
                    not self.index.public and SOURCES[source][0] not in LEGACY_DIRECT
                ):
                    raise ValueError(f"Unsupported Packed H5 dataset_id={source} at step {step}")
                folder = self.index.root / SOURCES[source][0]
                if not folder.is_dir():
                    raise FileNotFoundError(f"Missing H5 directory for step {step}: {folder}")

    def resolve(self, plan, batch):
        """Freeze logical packed indices, including legacy mapped augmentation seeds."""
        def bind(request, pos, index):
            row = plan[0][request.step]
            sample = plan[1][index]
            path, stream, rows, _, mapped = self.index.select(sample, int(row["n"]))
            source = SOURCES[int(sample["dataset_id"])][0]
            scene = str(path.relative_to((self.index.root / source).resolve()))
            slot = index - int(row["sample_start"])
            selected = Selection(source, scene, tuple(map(int, rows[:request.views])),
                                 int(sample["selection_seed"]), slot)
            return Slot(index, selected, stream, int(self.seed + mapped),
                        sample["selection_digest"].decode(), int(sample["ref_width"]),
                        int(sample["ref_height"]))
        return batch.resolve(bind)

    def __call__(self, selection, row, step, slot, take):
        selected = self.index.select(selection, int(row["n"]))
        return self.decode(selected, selection, row, take, replay_slot=f"{step}-{slot}")
