"""ScanNet v4 calibrated RGB-D recordings with JPEG and zlib depth."""

import struct
import zlib

import cv2
import numpy as np

from .sources import frame


def sens(path, limit):
    with path.open("rb") as f:
        version, size = struct.unpack("<IQ", f.read(12))
        if version != 4 or size > 4096:
            raise ValueError("Invalid ScanNet v4 header")
        f.seek(size, 1)
        color, rc, depth, rd = np.frombuffer(f.read(256), "<f4").reshape(4, 4, 4)
        rgb_codec, depth_codec, w, h, dw, dh, scale, total = struct.unpack("<6IfQ", f.read(36))
        if min(w, h, dw, dh) == 0 or max(w * h, dw * dh) > 32 * 1024**2 or not np.isfinite(scale):
            raise ValueError("Invalid ScanNet dimensions or depth scale")
        if (rgb_codec, depth_codec) != (2, 1) or not np.allclose(rc, rd) or not scale > 0:
            raise ValueError("Expected calibrated ScanNet JPEG/zlib recording")
        count = min(total, limit) if limit else total
        offsets = []
        for _ in range(total):
            pose = np.frombuffer(f.read(64), "<f4").reshape(4, 4)
            _, _, a, b = struct.unpack("<4Q", f.read(32))
            if a + b > 128 * 1024**2:
                raise ValueError("Invalid ScanNet packet size")
            if np.isfinite(pose).all():
                offsets.append((f.tell(), a, b, pose))
                if len(offsets) == count:
                    break
            f.seek(a + b, 1)

    def frames():
        k = depth[:3, :3]
        warp = k @ np.linalg.inv(color[:3, :3])
        with path.open("rb") as f:
            for start, a, b, pose in offsets:
                f.seek(start)
                rgb = cv2.imdecode(np.frombuffer(f.read(a), np.uint8), cv2.IMREAD_COLOR)
                if rgb is None or rgb.shape[:2] != (h, w):
                    raise ValueError("Invalid ScanNet JPEG")
                rgb = cv2.warpPerspective(rgb, warp, (dw, dh))
                decoder = zlib.decompressobj()
                pixels = decoder.decompress(f.read(b), 2 * dw * dh + 1)
                if not decoder.eof or len(pixels) != 2 * dw * dh:
                    raise ValueError("Invalid ScanNet depth payload")
                z = np.frombuffer(pixels, "<u2").reshape(dh, dw)
                yield frame(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), z.astype(np.float32) / scale, k, pose)

    return frames(), len(offsets)
