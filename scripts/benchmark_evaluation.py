"""Compare identical canonical neural laps with serial and parallel CPU evaluation."""

from __future__ import annotations

import argparse
import platform
from pathlib import Path

import numpy as np
import torch

from flydriver.best_policy import BestPolicyStore
from flydriver.graph import load_graph
from flydriver.learning import evaluate, write_report
from flydriver.resources import available_cpu_count, training_thread_count
from flydriver.track import SHANGHAI_TRACK_ID


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=training_thread_count())
    args = parser.parse_args()
    if args.output.exists() or not 2 <= args.workers <= training_thread_count():
        raise ValueError("Choose a new report and 2 or more workers within the 75% CPU budget")
    graph = load_graph()
    checkpoint = args.checkpoint or BestPolicyStore(graph).checkpoint
    serial = evaluate(graph, checkpoint, workers=1)
    parallel = evaluate(graph, checkpoint, workers=args.workers)
    ignored = {"wall_seconds", "inference_workers"}
    if {k: v for k, v in serial.items() if k not in ignored} != {
        k: v for k, v in parallel.items() if k not in ignored
    }:
        raise ValueError("Serial and parallel driving results differ")
    report = {
        "track_id": SHANGHAI_TRACK_ID,
        "method": "identical_ten_start_evaluation_pair",
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "available_logical_cpus": available_cpu_count(),
            "single_thread_workers": args.workers,
        },
        "serial": serial,
        "parallel": parallel,
        "driving_metrics_identical": True,
        "limitations": (
            "One sequential serial/parallel pair on the same weights and starts. "
            "Includes worker startup and scoring, excludes parent model loading in both. "
            "Other local work and CPU scheduling can affect wall time; no training-only "
            "or general scaling claim."
        ),
    }
    write_report(args.output, report)
    print({"serial_seconds": serial["wall_seconds"], "parallel_seconds": parallel["wall_seconds"]})


if __name__ == "__main__":
    main()
