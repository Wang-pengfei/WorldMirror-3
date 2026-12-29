"""Prepare and verify packed training data. Run a command with --help for details."""

import argparse
import sys
from importlib import import_module


def main():
    commands = {
        "replay": "replay",
        "prepare": "prepare",
        "reconstruct": "reconstruct",
        "convert": "convert",
        "multiview": "multiview",
        "pack": "pack",
        "check": "check",
        "index": "index",
        "export": "preprocess",
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=commands)
    args = parser.parse_args(sys.argv[1:2])
    import_module(".data.preprocess." + commands[args.command], __package__).main(sys.argv[2:])


if __name__ == "__main__":
    main()
