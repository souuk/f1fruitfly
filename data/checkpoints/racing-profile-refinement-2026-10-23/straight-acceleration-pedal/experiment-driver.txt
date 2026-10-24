"""Collect racing-teacher targets and run a bounded, gated neural refinement."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from filter_teacher_demonstrations import filter_teacher

from flydriver.best_policy import BestPolicyStore
from flydriver.graph import load_graph
from flydriver.learning import (
    collect_demonstrations,
    load_demonstrations,
    load_driving_controller,
    write_report,
)
from flydriver.racing import RacingConfig, RacingTeacher
from flydriver.resources import training_thread_count
from flydriver.track import SHANGHAI_TRACK_ID, Track


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261024)
    parser.add_argument("--on-policy", action="store_true")
    parser.add_argument("--mixes", type=float, nargs="+", default=[0.03, 0.1, 0.3])
    parser.add_argument("--ridges", type=float, nargs="+", default=[0.0001, 0.01])
    parser.add_argument("--teacher-plan", type=Path)
    parser.add_argument("--coordinated-epochs", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=0.00001)
    parser.add_argument("--teacher-mix", type=float, default=0.03)
    parser.add_argument("--objective", choices=["logits", "actions"], default="logits")
    parser.add_argument("--straight-acceleration", action="store_true")
    args = parser.parse_args()
    threads = training_thread_count()
    if args.output.exists() or not 1 <= args.workers <= threads or args.coordinated_epochs < 0:
        raise ValueError("Use fresh output and workers within the 75% CPU budget")
    if args.straight_acceleration and (not args.on_policy or args.coordinated_epochs):
        raise ValueError("Straight acceleration requires an on-policy pedal-only fit")
    args.output.mkdir(parents=True)
    started = time.perf_counter()
    track, graph = Track.shanghai(), load_graph()
    report = {
        "track_id": SHANGHAI_TRACK_ID,
        "graph_id": graph.graph_id,
        "method": "racing_profile_neural_refinement",
        "seed": args.seed,
        "training_threads": threads,
        "inference_workers": args.workers,
        "on_policy": args.on_policy,
        "status": "collecting",
    }
    # Preserve the exact runner used, even if the checkout changes after this run.
    (args.output / "experiment-driver.txt").write_bytes(Path(__file__).read_bytes())
    plan = args.output / "teacher.npz"
    teacher = (
        RacingTeacher.load(args.teacher_plan, track)
        if args.teacher_plan
        else RacingTeacher(
            track,
            np.zeros(len(track.center)),
            RacingConfig(
                grip_fraction=0.6,
                brake_fraction=0.6,
                lookahead_seconds=0.65,
                speed_cap_mps=60,
            ),
        )
    )
    teacher.save(plan, {"purpose": report["method"]})
    report["teacher_plan_sha256"] = hashlib.sha256(plan.read_bytes()).hexdigest()
    try:
        initial = args.output / "collection-source.pt"
        if args.on_policy:
            initial.write_bytes(BestPolicyStore(graph).checkpoint.read_bytes())
        collection = collect_demonstrations(
            args.output / "raw.npz",
            graph,
            laps=2,
            sections=0 if args.on_policy else 128,
            seed=args.seed,
            standing_starts=True,
            teacher_plan=plan,
            rollout_checkpoint=initial if args.on_policy else None,
            policy_laps=2 if args.on_policy else 0,
            policy_lap_seconds=600,
        )
        write_report(args.output / "collection.json", collection)
        if args.on_policy:
            obs, targets, episodes, metadata = load_demonstrations(args.output / "raw.npz", graph)
            if not all(row["complete_lap"] for row in metadata["episodes"][2:]):
                raise ValueError("Both source neural laps must complete before fitting")
            mask = episodes >= 2
            if args.straight_acceleration:
                parent = load_driving_controller(initial, graph, track)
                with torch.inference_mode():
                    before = parent(torch.from_numpy(obs)).numpy()
                straight = (
                    mask
                    & (obs[:, 8] >= 0.98)
                    & (abs(before[:, 0]) <= 0.03)
                    & (before[:, 1] >= 0)
                    & (targets[:, 1] > before[:, 1])
                )
                accelerated = targets[straight, 1].copy()
                targets = before.copy()
                targets[straight, 1] = accelerated
                report["straight_acceleration"] = {
                    "samples": int(straight.sum()),
                    "source_policy_samples": int(mask.sum()),
                    "forward_ray_min": 0.98,
                    "absolute_steering_max": 0.03,
                    "preserve_other_targets": True,
                }
                if not straight.any():
                    raise ValueError("Source trajectories contain no eligible acceleration states")
            accepted = {
                **metadata,
                "collection_method": "teacher_labels_on_complete_neural_laps",
                "source_samples": len(episodes),
                "samples": int(mask.sum()),
                "episodes": metadata["episodes"][2:],
                "laps": 0,
                "target_adjustment": report.get("straight_acceleration"),
            }
            np.savez_compressed(
                args.output / "accepted.npz",
                observations=obs[mask],
                actions=targets[mask],
                episodes=episodes[mask] - 2,
                metadata=json.dumps(accepted),
            )
            write_report(args.output / "accepted.json", accepted)
            covered = None
        else:
            accepted = filter_teacher(args.output / "raw.npz", args.output / "accepted.npz", graph)
            covered = sorted({row["start"]["start_gate"] for row in accepted["episodes"][2:]})
        report["accepted_section_gates"] = covered
        report["teacher_lap_times_seconds"] = [
            row["lap_time_seconds"] for row in collection["episodes"][:2]
        ]
        report["collection_wall_seconds"] = time.perf_counter() - started
        if not args.on_policy and covered != list(range(32)):
            raise ValueError("Teacher collection must retain successful sections at all 32 gates")
        report["status"] = "fitting"
        write_report(args.output / "report.json", report)
        command = [
            sys.executable,
            str(
                Path(__file__).with_name(
                    "train_curriculum_trial.py"
                    if args.coordinated_epochs
                    else "refine_pedal_readout.py"
                )
            ),
            "--dataset",
            str(args.output / "accepted.npz"),
            "--output",
            str(args.output / "trial"),
            "--evaluation-workers" if args.coordinated_epochs else "--workers",
            str(args.workers),
            "--validation-seed",
            str(args.seed + 1),
        ]
        if args.coordinated_epochs:
            initial = args.output / "initialize.pt"
            initial.write_bytes(BestPolicyStore(graph).checkpoint.read_bytes())
            command.extend(
                [
                    "--initialize-from",
                    str(initial),
                    "--epochs",
                    str(args.coordinated_epochs),
                    "--evaluation-interval",
                    "10",
                    "--learning-rate",
                    str(args.learning_rate),
                    "--teacher-mix",
                    str(args.teacher_mix),
                    "--seed",
                    str(args.seed),
                ]
            )
        else:
            command.extend(
                [
                    "--mixes",
                    *map(str, args.mixes),
                    "--ridges",
                    *map(str, args.ridges),
                    "--objective",
                    args.objective,
                ]
            )
        report["fit_command"] = command[1:]
        with (args.output / "training.log").open("w", encoding="utf-8") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        trial = json.loads((args.output / "trial/report.json").read_text(encoding="utf-8"))
        report.update(
            status="complete", promoted=trial["promoted"], global_best=trial["global_best"]
        )
    except Exception as error:
        report.update(status="failed", error=str(error))
        raise
    finally:
        torch.set_num_threads(threads)
        report["wall_seconds"] = time.perf_counter() - started
        write_report(args.output / "report.json", report)
    print({"promoted": report["promoted"], "wall_seconds": report["wall_seconds"]}, flush=True)


if __name__ == "__main__":
    main()
