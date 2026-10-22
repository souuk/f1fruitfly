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
    info = subparsers.add_parser(
        "graph-info", help="Inspect the bundled graph without network access"
    )
    info.add_argument("--graph", type=Path)
    play = subparsers.add_parser("play", help="Drive Shanghai with the keyboard")
    play.add_argument("--width", type=int, default=1440)
    play.add_argument("--height", type=int, default=900)
    play.add_argument("--frames", type=int, help="Exit after a bounded number of rendered frames")
    play.add_argument("--headless", action="store_true", help="Render offscreen; requires --frames")
    play.add_argument("--screenshot", type=Path, help="Save the final rendered frame as a PNG")
    play.add_argument(
        "--raw-inputs",
        action="store_true",
        help="Disable keyboard smoothing and automatic trail-braking assistance",
    )
    play.add_argument(
        "--probe",
        action="store_true",
        help="Show real untrained fly activity while you drive; network outputs are not applied",
    )
    for name, help_text in (
        ("check-controller", "Run checkpoint-1 acceptance checks on synthetic sensor inputs"),
        ("benchmark", "Measure controller-only CPU inference and update throughput"),
    ):
        diagnostic = subparsers.add_parser(name, help=help_text)
        diagnostic.add_argument("--graph", type=Path)
        diagnostic.add_argument("--seed", type=int, default=7)
        diagnostic.add_argument("--threads", type=int, default=1)
        diagnostic.add_argument("--report", type=Path)
        if name == "benchmark":
            diagnostic.add_argument("--iterations", type=int, default=200)

    args = parser.parse_args(argv)
    try:
        if args.command == "play":
            from flydriver.viewer import run_manual

            run_manual(
                width=args.width,
                height=args.height,
                headless=args.headless,
                frames=args.frames,
                screenshot=args.screenshot,
                raw_inputs=args.raw_inputs,
                probe=args.probe,
            )
            return 0
        if args.command == "prepare-data":
            from flydriver.prepare import prepare_data

            output = args.output or Path(f"data/processed/flywire783-{args.neurons}.npz")
            graph = prepare_data(output, args.cache_dir, count=args.neurons, offline=args.offline)
            result = {**graph.summary(), "output": str(output)}
        else:
            from flydriver.graph import DEFAULT_GRAPH_PATH, load_graph

            graph = load_graph(args.graph or DEFAULT_GRAPH_PATH)
            if args.command == "graph-info":
                result = {**graph.summary(), "provenance": graph.provenance}
            else:
                from flydriver.diagnostics import benchmark_controller, check_controller

                options = {"seed": args.seed, "threads": args.threads}
                if args.command == "check-controller":
                    result = {"graph": graph.summary(), **check_controller(graph, **options)}
                else:
                    result = benchmark_controller(graph, iterations=args.iterations, **options)
                if args.report:
                    args.report.parent.mkdir(parents=True, exist_ok=True)
                    args.report.write_text(
                        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                    )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result.get("passed", True) else 1
    except (OSError, ValueError, RuntimeError) as error:
        print(f"flydriver: {error}", file=sys.stderr)
        return 1
