"""Trajectory formats that require an optional dataset or serialization library."""

import itertools

import cv2
import numpy as np

from .pack import image


def adt(root, limit):
    from projectaria_tools.core import calibration
    from projectaria_tools.core.image import InterpolationMethod
    from projectaria_tools.core.stream_id import StreamId
    from projectaria_tools.projects.adt import (
        AriaDigitalTwinDataPathsProvider,
        AriaDigitalTwinDataProvider,
    )

    data = AriaDigitalTwinDataProvider(AriaDigitalTwinDataPathsProvider(str(root)).get_datapaths())
    sid = StreamId("214-1")
    camera = data.get_aria_camera_calibration(sid)
    focal = float(camera.get_focal_lengths()[0]) * 512 / camera.get_image_size()[0]
    pin = calibration.get_linear_camera_calibration(
        512, 512, focal, "camera-rgb", camera.get_transform_device_camera()
    )
    rotated = calibration.rotate_camera_calib_cw90deg(pin)
    extrinsic = rotated.get_transform_device_camera().to_matrix()
    fx, fy = rotated.get_focal_lengths()
    x, y = rotated.get_principal_point()
    k = [[fx, 0, x - 64], [0, fy, y - 64], [0, 0, 1]]
    start, stop = data.get_start_time_ns(), data.get_end_time_ns()
    valid = (
        int(t)
        for t in data.get_aria_device_capture_timestamps_ns(sid)
        if start <= t <= stop and data.get_aria_3d_pose_by_timestamp_ns(int(t)).is_valid()
    )
    timestamps = list(itertools.islice(valid, 0, None if limit is None else limit * 3, 3))

    def frames():
        for t in timestamps:
            rgb = data.get_aria_image_by_timestamp_ns(t, sid).data().to_numpy_array()
            z = data.get_depth_image_by_timestamp_ns(t, sid).data().to_numpy_array()
            rgb = calibration.distort_by_calibration(rgb, pin, camera, InterpolationMethod.BILINEAR)
            z = calibration.distort_by_calibration(z.astype(np.float32), pin, camera)
            pose = data.get_aria_3d_pose_by_timestamp_ns(t).data().transform_scene_device.to_matrix()
            yield {
                "rgb": np.rot90(rgb, -1)[64:-64, 64:-64],
                "depth_m": np.rot90(z, -1)[64:-64, 64:-64] / 1000,
                "K": k,
                "c2w": pose @ extrinsic,
            }

    return frames(), len(timestamps)


def scene_messages():
    # The SceneNet wire format includes a large instance catalog. Decode only camera fields.
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

    spec = descriptor_pb2.FileDescriptorProto(name="scenenet_views.proto", syntax="proto2")
    field = descriptor_pb2.FieldDescriptorProto

    def message(name, fields):
        msg = spec.message_type.add(name=name)
        for index, key, kind, many in fields:
            item = msg.field.add(
                name=key, number=index, label=field.LABEL_REPEATED if many else field.LABEL_OPTIONAL
            )
            if isinstance(kind, str):
                item.type = field.TYPE_MESSAGE
                item.type_name = kind
            else:
                item.type = kind

    message("Position", [(i, k, field.TYPE_FLOAT, False) for i, k in enumerate("xyz", 1)])
    message("Pose", [(1, "camera", "Position", False), (2, "lookat", "Position", False)])
    message(
        "View",
        [
            (1, "frame_num", field.TYPE_INT32, False),
            (2, "open", "Pose", False),
            (3, "close", "Pose", False),
        ],
    )
    message("Trajectory", [(3, "views", "View", True), (4, "render_path", field.TYPE_STRING, False)])
    message("Collection", [(1, "trajectories", "Trajectory", True)])
    desc = descriptor_pool.DescriptorPool().Add(spec)
    return message_factory.GetMessageClass(desc.message_types_by_name["Collection"])


def scenenet(root, limit):
    split = root.parents[2].name
    filename = f"scenenet_rgbd_{split}.pb"
    data = scene_messages().FromString((root.parents[4] / "protobufs" / filename).read_bytes())
    name = "/".join(root.parts[-2:])
    views = next(t.views for t in data.trajectories if t.render_path == name)[:limit]
    fx, fy = 160 / np.tan(np.pi / 6), 120 / np.tan(np.pi / 8)
    y, x = np.indices((240, 320))
    factor = np.sqrt(1 + ((x - 160) / fx) ** 2 + ((y - 120) / fy) ** 2)

    def midpoint(a, b):
        return np.array([a.x + b.x, a.y + b.y, a.z + b.z]) / 2

    def frames():
        for view in views:
            pos = midpoint(view.open.camera, view.close.camera)
            forward = midpoint(view.open.lookat, view.close.lookat) - pos
            forward /= np.linalg.norm(forward)
            right = np.cross(forward, [0, 1, 0])
            right /= np.linalg.norm(right)
            pose = np.eye(4)
            pose[:3, :3] = np.stack([right, np.cross(forward, right), forward], axis=1)
            pose[:3, 3] = pos
            rgb = image(root / f"photo/{view.frame_num}.jpg")
            ray = image(root / f"depth/{view.frame_num}.png", cv2.IMREAD_UNCHANGED)
            yield {
                "rgb": rgb, "depth_m": ray / 1000 / factor, "K": [[fx, 0, 160], [0, fy, 120], [0, 0, 1]], "c2w": pose
            }

    return frames(), len(views)
