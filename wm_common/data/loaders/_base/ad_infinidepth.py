"""Camera filtering shared by autonomous-driving H5 packers and loaders."""
import json
import os.path as osp

from wm_common.utils.depth import depth_edge


def clean_infinidepth(depth, edge_rtol=0.1, ml=None, far_clamp=0.0):
    """Clean the dense infinidepth (operates on the given-resolution map):
    (1) drop flying points via depth_edge(rtol), (2) zero everything
    OUTSIDE the per-camera LiDAR-covered band [top,bot] x [left,right] read from
    maskline.json. ``ml`` is that camera's dict; None/empty -> keep full frame.
    (3) far-depth clamp: zero depth beyond ``far_clamp`` metres (the LiDAR reach;
    infinidepth extrapolates past it). 0 disables. Returns a copy; invalid -> 0."""
    d = depth.copy()
    if edge_rtol and edge_rtol > 0:
        em = depth_edge(d, rtol=float(edge_rtol))
        d[em] = 0.0
    if ml:
        H, W = d.shape
        top = int(round(float(ml.get("top", 0.0)) * H))
        bot = int(round(float(ml.get("bot", 1.0)) * H))
        left = int(round(float(ml.get("left", 0.0)) * W))
        right = int(round(float(ml.get("right", 1.0)) * W))
        if top > 0:   d[:top] = 0.0
        if bot < H:   d[bot:] = 0.0
        if left > 0:  d[:, :left] = 0.0
        if right < W: d[:, right:] = 0.0
    if far_clamp and far_clamp > 0:
        d[d > far_clamp] = 0.0
    return d


# ── skip_scenes.json support (camera-level) ──────────────────────────────────
# skip_scenes.json lives next to this file. Entries are per-dataset lists of
# "{scene}/{cam}" (or absolute paths, normalized). A camera is skipped if
# "{scene_uuid}/{cam_name}" matches any entry. Both packer and loader use this
# so a flagged camera's frames never enter the H5 AND are excluded at load time.
_SKIP_JSON = osp.join(osp.dirname(__file__), "skip_scenes.json")


def _normalize_scene_name(name):
    """Strip the storage prefix from absolute paths; leave relative names as-is."""
    if not name.startswith("/"):
        return name
    parts = name.strip("/").split("/")
    return "/".join(parts[2:]) if len(parts) > 2 else name


def load_skip_set(dataset_key):
    """Return a set of normalized skip entries for ``dataset_key`` from
    skip_scenes.json. Empty set if file/key absent."""
    try:
        with open(_SKIP_JSON) as f:
            d = json.load(f)
    except Exception:
        return set()
    return {_normalize_scene_name(s) for s in d.get(dataset_key, [])}


def is_cam_skipped(skip_set, scene_uuid, cam_name):
    """True if "{scene_uuid}/{cam_name}" (or just scene_uuid) is in skip_set.
    Camera-level: matches the full scene/cam key; also matches a bare scene
    entry (skip whole scene)."""
    if not skip_set:
        return False
    key = _normalize_scene_name(f"{scene_uuid}/{cam_name}")
    if key in skip_set:
        return True
    # bare-scene entry -> skip all cameras of that scene
    return _normalize_scene_name(str(scene_uuid)) in skip_set
