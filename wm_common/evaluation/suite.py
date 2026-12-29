"""Scene membership and required metrics for the shared Dense + Oxford protocol."""

import json
from pathlib import Path

# Processed Oxford Spires sequences sampled every 12 frames.
OXFORD_FRAMES = {
    "bodleian-library-02": 320,
    "keble-college-02": 320,
    "observatory-quarter-01": 320,
    "christ-church-02": 319,
    "keble-college-03": 320,
    "observatory-quarter-02": 320,
    "christ-church-03": 320,
    "keble-college-04": 320,
    "christ-church-05": 320,
    "keble-college-05": 320,
}


def required_metrics(source):
    groups = ["camera", "trajectory", "motion_direction"]
    if source not in {"kitti_odometry", "oxford_spires"}:
        groups.extend(("depth", "tgm"))
    if source in {"7scenes", "nrgbd", "scannetpp"}:
        groups.extend(("pointcloud_gt_pose", "pointcloud_pred_pose"))
    return groups


def scene_manifest():
    """Load the same frame index as the Dense readers, without model scores."""
    path = Path(__file__).parent / "data/eval/spatialbench_scene_indices/all_scenes.json"
    scenes = {}
    for row in json.loads(path.read_text()):
        source, scene = row["source_dataset"], row["scene_id"]
        scenes[f"{source}/dense/{scene}"] = dict(
            source_dataset=source, scene_id=scene, num_frames=len(row["frame_indices"])
        )
    for scene, count in OXFORD_FRAMES.items():
        scenes[f"oxford_spires/dense/{scene}"] = dict(
            source_dataset="oxford_spires", scene_id=scene, num_frames=count
        )
    if len(scenes) != 119 or sum(row["num_frames"] for row in scenes.values()) != 66415:
        raise ValueError("Expected 119 scenes and 66,415 frames in the shared benchmark")
    return scenes
