"""Index packed temporal H5 scenes."""
import argparse
import json
from pathlib import Path

from ..storage.index import scenes


def main(argv=None):
    from wm_common.data.sampling import SOURCES

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("source", choices=[x[0] for x in SOURCES.values()])
    args = parser.parse_args(argv)
    records = scenes(args.root, args.source)
    if not records:
        parser.error("No eligible scenes")
    with (args.root / (args.source + ".json")).open("x") as output:
        json.dump(records, output, default=int)
    print(args.source, len(records), sum(r[1] for r in records))


if __name__ == "__main__":
    main()
