"""Inspect physical H5 scenes without writing an index or loading model weights."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .registry import ALIASES, REGISTRY


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=sorted(REGISTRY.keys() | ALIASES.keys()))
    parser.add_argument("path", type=Path, help="One H5 file or a packed source directory")
    parser.add_argument("--limit", type=int, default=3, help="Maximum scenes to inspect")
    args = parser.parse_args(argv)
    if args.limit < 1:
        parser.error("--limit must be positive")
    from .storage.index import catalog

    i = 0
    try:
        for i, scene in enumerate(catalog(args.path, args.source), 1):
            print(json.dumps(asdict(scene), ensure_ascii=False))
            if i >= args.limit:
                return
        if not i:
            parser.error("No matching H5 scenes")
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
