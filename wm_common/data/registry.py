"""Source metadata only. Trainers own the loader factories and task-specific defaults."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    loader: str
    class_name: str
    plan_id: int | None = None
    label: str | None = None
    module: str | None = None  # Optional fully qualified native adapter module.


# Never renumber a source. Existing plans store numeric IDs, including gaps.
REGISTRY = {
    "a2d2": Source("a2d2", "A2D2_H5_Multi", 35, "A2D2"),
    "adt": Source("adt", "ADT_H5_Multi", 0, "ADT"),
    "arkitscenes": Source("arkitscenes", "ARKitScenes_H5_Multi"),
    "ase": Source("ase", "ASE_H5_Multi", 1, "ase"),
    "bedlam": Source("bedlam", "BEDLAM_H5_Multi", 2, "BEDLAM"),
    "behavior1k": Source("behavior1k", "Behavior1K_H5_Multi", 3, "Behavior1K"),
    "blendedmvs": Source("blendedmvs", "BlendedMVS_H5_Multi", 4, "BlendedMVS"),
    "card": Source("card", "CARD_H5_Multi", 6, "CARD"),
    "co3d": Source("co3d", "Co3d_H5_Multi", 36, "Co3d"),
    "ddad": Source("ddad", "DDAD_H5_Multi", 37, "DDAD"),
    "dl3dv": Source("dl3dv", "DL3DV_H5_Multi", 38, "DL3DV"),
    "droid": Source("droid", "DROID_H5_Multi", 45, "DROID"),
    "dsec": Source("dsec", "DSEC_H5_Multi", 7, "DSEC"),
    "dynamic_replica": Source("dynamic_replica", "DynamicReplica_H5_Multi"),
    "eden": Source("eden", "EDEN_H5"),
    "gauuscene": Source("gauuscene", "GauUScene_H5_Multi", 8, "GauUScene"),
    "gtasfm": Source("gtasfm", "GTASfM_H5_Multi", 9, "GTASfM"),
    "habitat": Source("habitat", "Habitat_H5_Multi"),
    "holo360d": Source("holo360d", "Holo360D_H5_Multi", 33, "Holo360D"),
    "hypersim": Source("hypersim", "HyperSim_H5_Multi", 39, "HyperSimFiltered"),
    "irs": Source("irs", "IRS_H5"),
    "kitscenes": Source("kitscenes", "KITScenes_H5_Multi", 40, "KITScenes"),
    "kitti360": Source("kitti360", "KITTI360_H5_Multi", 10, "KITTI360"),
    "mapfree": Source("mapfree", "MapFree_H5_Multi", 41, "MapFree"),
    "matrixcity": Source("matrixcity", "MatrixCity_H5_Multi", 11, "MatrixCity"),
    "megadepth": Source("megadepth", "MegaDepth_H5_Multi"),
    "megadepth_x": Source("megadepth_x", "MegaDepthX_H5_Multi"),
    "midair": Source("midair", "MidAir_H5_Multi", 12, "midair"),
    "mill19": Source("mill19", "Mill19_H5_Multi", 13, "Mill19"),
    "mp3d": Source("mp3d", "MP3D_H5_Multi"),
    "mvs_synth": Source("mvs_synth", "MVS_Synth_H5_Multi", 14, "MVS_Synth"),
    "omnigame": Source("omnigame", "OmniGame_H5_Multi", 15, "OmniGame"),
    "omniobject3d": Source("omniobject3d", "OmniObject3D_H5_Multi"),
    "pandaset": Source("pandaset", "PandaSet_H5_Multi", 16, "PandaSet"),
    "panocarla": Source("panocarla", "PanoCARLA_H5_Multi", 34, "PanoCARLA"),
    "pointodyssey": Source("pointodyssey", "PointOdyssey_H5_Multi", 42, "PointOdysseyRepaired"),
    "rawmantic": Source("rawmantic", "Rawmantic_H5_Multi", 46, "Rawmantic"),
    "sailvos": Source("sailvos", "SailVos_H5_Multi"),
    "scannet": Source("scannet", "ScanNet_H5_Multi", 17, "ScanNet"),
    "scannetpp": Source("scannetpp", "ScanNetpp_H5_Multi"),
    "scannetpp_dslr": Source("scannetpp", "ScanNetpp_H5_Multi", 19, "ScanNetpp"),
    "scannetpp_dslr_iphone": Source("scannetpp", "ScanNetpp_H5_Multi", 18, "ScanNetpp"),
    "scenenet": Source("scenenet", "SceneNet_H5_Multi", 20, "SceneNet"),
    "spring": Source("spring", "Spring_H5_Multi", 43, "Spring"),
    "synscapes": Source("synscapes", "SynScapes_H5"),
    "tartanair": Source("tartanair", "TartanAir_H5_Multi", 21, "TartanAir"),
    "tartanair_v2": Source("tartanair", "TartanAir_H5_Multi", 22, "TartanAir"),
    "tartanground": Source("tartanground", "TartanGround_H5_Multi", 23, "TartanGround"),
    "taskonomy": Source("taskonomy", "Taskonomy_H5_Multi"),
    "threedkb": Source("threedkb", "ThreeDKenBurns_H5"),
    "uavscenes": Source("uavscenes", "UAVscenes_H5_Multi", 24, "UAVscenes"),
    "unreal4k": Source("unreal4k", "UnReal4K_H5_Multi"),
    "urbanscene3d": Source("urbanscene3d", "UrbanScene3D_H5_Multi", 29, "UrbanScene3D"),
    "urbansyn": Source("urbansyn", "UrbanSyn_H5"),
    "vkitti2": Source("vkitti2", "VirtualKITTI2_H5_Multi", 30, "VirtualKITTI2"),
    "waymo_v2": Source("waymo_v2", "WaymoV2_H5_Multi", 31, "WaymoV2"),
    "wildrgbd": Source("wildrgbd", "WildRGBD_H5_Multi", 44, "WildRGBD"),
    "xperience": Source("xperience", "Xperience_H5_Multi", 32, "XperienceFiltered"),
}
# v1 is the WM3 recipe ID. Both readers use the same tartanair root.
ALIASES = {"tartanair_v1": "tartanair"}


def canonical(name):
    key = ALIASES.get(name, name)
    if key not in REGISTRY:
        raise ValueError(f"Unknown data source: {name}")
    return key


SOURCES = dict(sorted(
    (spec.plan_id, (key, spec.label))
    for key, spec in REGISTRY.items() if spec.plan_id is not None
))
