"""Collect actor-state corrections and fit one gated recovery of a rejected speed trial."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from flydriver.graph import load_graph
from flydriver.learning import driving_score, load_demonstrations, write_report
from flydriver.resources import training_thread_count
from flydriver.teacher import TeacherConfig
from flydriver.track import SHANGHAI_TRACK_ID


def recovery_actor(report):
    if report["track_id"] != SHANGHAI_TRACK_ID or report["promoted"]:
        raise ValueError("Recovery requires a rejected current-Shanghai trial")
    candidates = report["training"]["driving_selection_history"]
    if not candidates:
        raise ValueError("The trial has no evaluated candidates")
    strongest = max(candidates, key=lambda row: driving_score(row["evaluation"]))
    evaluation = strongest["evaluation"]
    path = Path(strongest["checkpoint_path"])
    if (
        evaluation.get("track_id") != SHANGHAI_TRACK_ID
        or evaluation.get("graph_id") != load_graph().graph_id
        or evaluation.get("driver") != "learned_sensor_only"
        or hashlib.sha256(path.read_bytes()).hexdigest() != evaluation["checkpoint_sha256"]
    ):
        raise ValueError("The retained candidate does not match its measured identity")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True, help="Rejected trial report.json")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--attempts", type=int, default=4)
    parser.add_argument("--seed", type=int, default=59)
    parser.add_argument("--collection-seed", type=int, default=20261202)
    parser.add_argument("--validation-seed", type=int, default=20261203)
    parser.add_argument("--evaluation-workers", type=int, default=1)
    parser.add_argument(
        "--teacher-plan", type=Path, help="Required for matching racing-plan datasets"
    )
    args = parser.parse_args()
    if not 1 <= args.evaluation_workers <= training_thread_count():
        raise ValueError("Evaluation workers must fit the default 75% CPU budget")
    if args.output.exists() or args.epochs < 1 or args.attempts < 2:
        raise ValueError("Choose a new output, positive epochs and at least two source attempts")
    source = json.loads(args.trial.read_text(encoding="utf-8"))
    actor = recovery_actor(source)
    base_digest = hashlib.sha256(args.base.read_bytes()).hexdigest()
    if base_digest != source["training"]["data_sha256"]:
        raise ValueError("The base dataset does not match the rejected trial")
    metadata = load_demonstrations(args.base, load_graph())[3]
    plan_digest = metadata.get("teacher_plan_sha256")
    max_speed = metadata["teacher_config"].get("max_speed")
    cruise_config = None
    if plan_digest is None:
        if args.teacher_plan is not None:
            raise ValueError("A cruise dataset cannot use a racing teacher plan")
        cruise_config = TeacherConfig(**metadata["teacher_config"])
        teacher_options = ["--teacher-config", str(args.output / "teacher-config.json")]
    else:
        if (
            args.teacher_plan is None
            or hashlib.sha256(args.teacher_plan.read_bytes()).hexdigest() != plan_digest
        ):
            raise ValueError("Recovery requires the dataset's matching teacher plan")
        teacher_options = ["--teacher-plan", str(args.teacher_plan)]
    args.output.mkdir(parents=True)
    if cruise_config is not None:
        write_report(args.output / "teacher-config.json", asdict(cruise_config))
    raw = args.output / "corrections.npz"
    merged = args.output / "demonstrations.npz"
    training = args.output / "training"
    commands = [
        [
            "scripts/collect_failure_recoveries.py",
            "--checkpoint",
            str(actor),
            "--output",
            str(raw),
            "--attempts",
            str(args.attempts),
            *teacher_options,
            "--seed",
            str(args.collection_seed),
        ],
        [
            "scripts/collect_teacher_corrections.py",
            "--base",
            str(args.base),
            "--corrections",
            str(raw),
            "--output",
            str(merged),
        ],
        [
            "scripts/train_curriculum_trial.py",
            "--dataset",
            str(merged),
            "--output",
            str(training),
            "--epochs",
            str(args.epochs),
            "--evaluation-interval",
            "25",
            "--initialize-from",
            str(actor),
            "--learning-rate",
            "0.0001",
            "--seed",
            str(args.seed),
            "--validation-seed",
            str(args.validation_seed),
            "--evaluation-workers",
            str(args.evaluation_workers),
        ],
    ]
    write_report(
        args.output / "source.json",
        {
            "track_id": SHANGHAI_TRACK_ID,
            "source_report": str(args.trial),
            "source_report_sha256": hashlib.sha256(args.trial.read_bytes()).hexdigest(),
            "source_actor": str(actor),
            "source_actor_sha256": hashlib.sha256(actor.read_bytes()).hexdigest(),
            "base_sha256": base_digest,
            "max_speed_mps": max_speed,
            "teacher_plan_sha256": plan_digest,
            "teacher_config": metadata["teacher_config"],
            "commands": commands,
        },
    )
    for index, command in enumerate(commands):
        with (args.output / f"step-{index + 1}.log").open("w", encoding="utf-8") as log:
            subprocess.run(
                [sys.executable, *command], stdout=log, stderr=subprocess.STDOUT, check=True
            )
    result = json.loads((training / "report.json").read_text(encoding="utf-8"))
    write_report(
        args.output / "report.json",
        {
            "track_id": SHANGHAI_TRACK_ID,
            "method": "one_bounded_failure_recovery_trial",
            "training_report": str(training / "report.json"),
            "promoted": result["promoted"],
            "global_best": result["global_best"],
        },
    )
    print({"promoted": result["promoted"], "report": str(args.output / "report.json")})


if __name__ == "__main__":
    main()
