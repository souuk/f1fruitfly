"""Advance bounded racing-teacher DAgger only while independent driving progresses."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from flydriver.learning import driving_score, write_report
from flydriver.resources import training_thread_count
from flydriver.track import SHANGHAI_TRACK_ID


def strongest(report):
    return max(
        report["training"]["driving_selection_history"],
        key=lambda row: driving_score(row["evaluation"]),
    )["evaluation"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--teacher-plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists() or args.rounds < 1 or not 1 <= args.workers <= training_thread_count():
        raise ValueError("Use fresh output, positive rounds and workers within the CPU budget")
    args.output.mkdir(parents=True)
    (args.output / "runner.txt").write_bytes(Path(__file__).read_bytes())
    started = time.perf_counter()
    source, base = args.trial, args.base
    prior = strongest(json.loads(source.read_text(encoding="utf-8")))
    report = {"track_id": SHANGHAI_TRACK_ID, "rounds": [], "status": "running"}
    try:
        for index in range(args.rounds):
            stage = args.output / f"round-{index + 1}"
            command = [
                sys.executable,
                str(Path(__file__).with_name("recover_curriculum_trial.py")),
                "--trial",
                str(source),
                "--base",
                str(base),
                "--teacher-plan",
                str(args.teacher_plan),
                "--output",
                str(stage),
                "--epochs",
                str(args.epochs),
                "--attempts",
                "4",
                "--seed",
                str(163 + index),
                "--collection-seed",
                str(20261129 + index * 2),
                "--validation-seed",
                str(20261130 + index * 2),
                "--evaluation-workers",
                str(args.workers),
            ]
            with (args.output / f"round-{index + 1}.log").open("w", encoding="utf-8") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            source = stage / "training/report.json"
            result = json.loads(source.read_text(encoding="utf-8"))
            measured = strongest(result)
            report["rounds"].append(
                {
                    "command": command[1:],
                    "prior_candidate": prior,
                    "strongest_candidate": measured,
                    "promoted": result["promoted"],
                    "global_best": result["global_best"],
                    "report": str(source),
                }
            )
            report["wall_seconds"] = time.perf_counter() - started
            write_report(args.output / "report.json", report)
            print(
                {
                    "round": index + 1,
                    "score": driving_score(measured),
                    "promoted": result["promoted"],
                },
                flush=True,
            )
            if result["promoted"]:
                report["stop_reason"] = "Candidate passed both publication gates"
                break
            if driving_score(measured) <= driving_score(prior):
                report["stop_reason"] = (
                    "Recovery did not improve the source candidate's autonomous driving"
                )
                break
            prior, base = measured, stage / "demonstrations.npz"
        else:
            report["stop_reason"] = "Completed the bounded recovery budget"
        report["status"] = "complete"
    except Exception as error:
        report.update(status="failed", error=str(error))
        raise
    finally:
        report["wall_seconds"] = time.perf_counter() - started
        write_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
