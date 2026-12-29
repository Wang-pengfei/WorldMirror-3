"""Convert one camera or face of a legacy RGB-D file to a single native stream."""

import numpy as np

from wm_common.data.normals import decode_normal
from wm_common.data.storage.schema import check_legacy_name, select
from wm_common.data.storage.frames import FrameReader
from wm_common.data.storage.handles import open_readonly

from .pack import publish


def import_h5(source, path, output, limit, camera):
    with open_readonly(path) as file:
        check_legacy_name(file, source)
        g, ids = select(file, source, camera)
        if ids is None:
            ids = range(len(g["poses"]))
        ids = ids[:limit]
        reader = FrameReader(g, rgb_key="rgb_" + (camera or "real") if source == "adt" else "rgb")
        enhanced = reader.enhanced
        relative = source in ("mill19", "urbanscene3d", "blendedmvs", "omnigame", "co3d", "dl3dv")

        def frames():
            for i in ids:
                color, z, raw = reader.read_raw(i)
                # Preserve the original codes: decoding and re-encoding a unit
                # vector can move a component to an adjacent quantization bin.
                if source == "scannet" and raw.dtype == np.uint8:
                    if not enhanced:
                        raw[z <= 0] = 128
                    normals = {"normal_u8": raw}
                else:
                    normals = {"normal": decode_normal(raw, None if enhanced else z)}
                yield {
                    "rgb": color,
                    "depth_m": z,
                    **normals,
                    "K": g["intrinsics"][i],
                    "c2w": g["poses"][i],
                }

        publish(source, output, {None: (frames(), len(ids))}, relative=relative, enhanced=enhanced)
