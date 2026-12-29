"""Pack native multi-view scenes or build their covisibility graphs."""

import argparse
from importlib import import_module

TOOLS = (
    "habitat", "megadepth", "mp3d", "omniobject3d", "sailvos", "scannet",
    "taskonomy", "unreal4k", "build_taskonomy_covis", "build_h5_streaming_covis",
    "build_streaming_covis_sidecars",
)


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool", choices=TOOLS)
    tool = parser.parse_args(argv[:1]).tool
    import_module(f".{tool}", __name__).main(argv[1:])
