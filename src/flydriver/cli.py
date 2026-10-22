"""Command-line tools available at the current implementation checkpoint."""

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="flydriver", description="A simplified controller based on real fly connectivity."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare-data", help="Extract verified public FlyWire 783 data")
    prepare.add_argument("--neurons", type=int, default=256)
    prepare.add_argument("--output", type=Path)
    prepare.add_argument("--cache-dir", type=Path, default=Path("data/raw"))
    prepare.add_argument("--offline", action="store_true", help="Require already cached sources")
    info = subparsers.add_parser("graph-info", help="Inspect the bundled graph without network access")
    info.add_argument("--graph", type=Path)

    args = parser.parse_args(argv)
    try:
        if args.command == "prepare-data":
            from flydriver.prepare import prepare_data

            output = args.output or Path(f"data/processed/flywire783-{args.neurons}.npz")
            graph = prepare_data(output, args.cache_dir, count=args.neurons, offline=args.offline)
            result = {**graph.summary(), "output": str(output)}
        else:
            from flydriver.graph import DEFAULT_GRAPH_PATH, load_graph

            graph = load_graph(args.graph or DEFAULT_GRAPH_PATH)
            result = {**graph.summary(), "provenance": graph.provenance}
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        print(f"flydriver: {error}", file=sys.stderr)
        return 1
