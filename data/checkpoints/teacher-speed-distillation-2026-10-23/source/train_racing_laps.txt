"""Compare two bounded fresh fly fits on clean, complete racing-teacher laps."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

from flydriver.graph import load_graph
from flydriver.learning import collect_demonstrations, write_report
from flydriver.racing import DEFAULT_RACING_PLAN
from flydriver.resources import training_thread_count
from flydriver.track import SHANGHAI_TRACK_ID


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--teacher-plan", type=Path, default=DEFAULT_RACING_PLAN)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--laps", type=int, default=12)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    threads = training_thread_count()
    if args.output.exists() or args.laps < 2 or args.epochs < 1 or not 1 <= args.workers <= threads:
        raise ValueError("Use a fresh output, at least two laps and workers within the CPU budget")
    args.output.mkdir(parents=True)
    (args.output / "runner.txt").write_bytes(Path(__file__).read_bytes())
    started = time.perf_counter()
    report = {"track_id": SHANGHAI_TRACK_ID, "status": "collecting", "trials": []}
    try:
        dataset = args.output / "teacher-laps.npz"
        collection = collect_demonstrations(
            dataset,
            load_graph(),
            laps=args.laps,
            sections=0,
            seed=20261126,
            teacher_plan=args.teacher_plan,
        )
        write_report(args.output / "collection.json", collection)
        report["collection_wall_seconds"] = time.perf_counter() - started
        for space in ("actions", "logits"):
            trial = args.output / space
            command = [
                sys.executable,
                str(Path(__file__).with_name("train_curriculum_trial.py")),
                "--dataset",
                str(dataset),
                "--output",
                str(trial),
                "--epochs",
                str(args.epochs),
                "--evaluation-interval",
                "50",
                "--evaluation-workers",
                str(args.workers),
                "--learning-rate",
                "0.001",
                "--loss-space",
                space,
                "--seed",
                "157",
                "--validation-seed",
                "20261127",
            ]
            report["status"] = f"fitting_{space}"
            write_report(args.output / "report.json", report)
            with (args.output / f"{space}.log").open("w", encoding="utf-8") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            result = json.loads((trial / "report.json").read_text(encoding="utf-8"))
            report["trials"].append(
                {
                    "loss_space": space,
                    "command": command[1:],
                    "promoted": result["promoted"],
                    "global_best": result["global_best"],
                }
            )
        report["status"] = "complete"
    except Exception as error:
        report.update(status="failed", error=str(error))
        raise
    finally:
        torch.set_num_threads(threads)
        report["wall_seconds"] = time.perf_counter() - started
        write_report(args.output / "report.json", report)
    print({"wall_seconds": report["wall_seconds"], "trials": report["trials"]}, flush=True)


if __name__ == "__main__":
    main()
