"""Advance bounded cruise-speed stages only after independently validated improvements."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from flydriver.best_policy import BestPolicyStore
from flydriver.graph import load_graph
from flydriver.learning import collect_demonstrations, write_report
from flydriver.racing import RacingTeacher
from flydriver.resources import training_thread_count
from flydriver.teacher import TeacherConfig
from flydriver.track import SHANGHAI_TRACK_ID, Track


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speeds", nargs="+", type=float, default=[24, 36])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--evaluation-workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261106)
    parser.add_argument(
        "--racing-plan",
        type=Path,
        help="Use an existing racing line with bounded offline speed targets",
    )
    args = parser.parse_args()
    if not 1 <= args.evaluation_workers <= training_thread_count():
        raise ValueError("Evaluation workers must fit the default 75% CPU budget")
    if args.racing_plan and any(value <= 0 for value in args.speeds):
        raise ValueError("Racing curriculum stages require positive offline speed targets")
    track = Track.shanghai() if args.racing_plan else None
    base_teacher = RacingTeacher.load(args.racing_plan, track) if args.racing_plan else None
    configs = [
        replace(base_teacher.config, speed_cap_mps=value)
        if base_teacher
        else TeacherConfig(max_speed=value)
        for value in args.speeds
    ]
    if args.output.exists() or args.epochs < 1:
        raise ValueError("Choose a new output directory and positive epoch count")
    if args.speeds != sorted(set(args.speeds)):
        raise ValueError("Curriculum speeds must be distinct and increasing")
    args.output.mkdir(parents=True)
    graph = load_graph()
    started = perf_counter()
    report = {"track_id": SHANGHAI_TRACK_ID, "method": "validated_cruise_curriculum", "stages": []}
    for index, (speed, config) in enumerate(zip(args.speeds, configs, strict=True)):
        store = BestPolicyStore(graph)
        if store.state["evaluation"]["completion_rate"] != 1:
            report["stop_reason"] = (
                "Current best must complete all ten canonical laps before increasing speed"
            )
            break
        stage = args.output / f"{speed:g}mps"
        stage.mkdir()
        initial = stage / "initialize.pt"
        initial.write_bytes(store.checkpoint.read_bytes())
        dataset = stage / "demonstrations.npz"
        teacher_options = {"teacher_config": config}
        if base_teacher:
            plan = stage / "teacher.npz"
            RacingTeacher(track, base_teacher.offsets, config, base_teacher.speed_gains).save(
                plan,
                {
                    "curriculum_source_sha256": hashlib.sha256(
                        args.racing_plan.read_bytes()
                    ).hexdigest()
                },
            )
            teacher_options = {"teacher_plan": plan}
        collection = collect_demonstrations(
            dataset,
            graph,
            laps=2,
            sections=128,
            seed=args.seed + index,
            **teacher_options,
        )
        write_report(stage / "collection.json", collection)
        trial_dir = stage / "training"
        with (stage / "training.log").open("w", encoding="utf-8") as log:
            subprocess.run(
                [
                    sys.executable,
                    "scripts/train_curriculum_trial.py",
                    "--dataset",
                    str(dataset),
                    "--output",
                    str(trial_dir),
                    "--epochs",
                    str(args.epochs),
                    "--initialize-from",
                    str(initial),
                    "--learning-rate",
                    "0.0003",
                    "--evaluation-interval",
                    "50",
                    "--evaluation-workers",
                    str(args.evaluation_workers),
                    "--seed",
                    str(31 + index),
                    "--validation-seed",
                    str(args.seed + 100 + index),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        trial = json.loads((trial_dir / "report.json").read_text(encoding="utf-8"))
        report["stages"].append(
            {
                "max_speed_mps": speed,
                "teacher_kind": "racing_line" if base_teacher else "conservative_centerline",
                "trial_report": str(trial_dir / "report.json"),
                "promoted": trial["promoted"],
                "global_best": trial["global_best"],
            }
        )
        report["wall_seconds"] = perf_counter() - started
        write_report(args.output / "report.json", report)
        if not trial["promoted"]:
            report["stop_reason"] = (
                "Stage did not improve the incumbent through both selection gates"
            )
            break
    else:
        report["stop_reason"] = "Completed all requested stages"
    report["wall_seconds"] = perf_counter() - started
    write_report(args.output / "report.json", report)
    print(report["stop_reason"])


if __name__ == "__main__":
    main()
