"""Learn faster teacher actions through the unchanged fly core and existing readout."""

from __future__ import annotations

import argparse
import hashlib
import time
from copy import deepcopy
from pathlib import Path

import torch
from refine_policy_bias import eligible, measured_evaluation

from flydriver.best_policy import BestPolicyStore
from flydriver.graph import load_graph
from flydriver.learning import (
    driving_score,
    load_demonstrations,
    load_driving_controller,
    write_report,
)
from flydriver.readout_refinement import distill_readout
from flydriver.resources import training_thread_count
from flydriver.track import SHANGHAI_TRACK_ID, Track


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--snapshots", nargs="+", type=int, default=[1, 25, 100, 200])
    parser.add_argument("--seed", type=int, default=149)
    parser.add_argument("--validation-seed", type=int, default=20261122)
    parser.add_argument("--full-laps-only", action="store_true")
    args = parser.parse_args()
    threads = training_thread_count()
    if args.output.exists() or not 1 <= args.workers <= threads:
        raise ValueError("Use fresh output and workers within the 75% CPU budget")
    graph = load_graph()
    obs, targets, episodes, metadata = load_demonstrations(args.dataset, graph)
    if args.full_laps_only:
        laps = metadata.get("laps", 0)
        if laps < 2 or not all(
            row.get("complete_lap") and row.get("valid")
            for row in metadata.get("episodes", [])[:laps]
        ):
            raise ValueError("Full-lap distillation requires two completed teacher episodes")
        mask = episodes < laps
        obs, targets, episodes = obs[mask], targets[mask], episodes[mask]
    store = BestPolicyStore(graph)
    args.output.mkdir(parents=True)
    (args.output / "runner.txt").write_bytes(Path(__file__).read_bytes())
    started = time.perf_counter()
    report = {
        "track_id": SHANGHAI_TRACK_ID,
        "graph_id": graph.graph_id,
        "method": "cached_fly_activity_logit_distillation",
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "teacher_config": metadata.get("teacher_config"),
        "teacher_plan_sha256": metadata.get("teacher_plan_sha256"),
        "training_threads": threads,
        "inference_workers": args.workers,
        "seed": args.seed,
        "validation_seed": args.validation_seed,
        "snapshots": args.snapshots,
        "learning_rate": args.learning_rate,
        "full_laps_only": args.full_laps_only,
        "candidates": [],
        "status": "running",
        "promoted": False,
    }
    try:
        with store.training_session():
            baseline = deepcopy(store.state)
            report["initial_best"] = baseline
            initial = args.output / "initial.pt"
            initial.write_bytes(store.checkpoint.read_bytes())
            write_report(args.output / "initial.json", baseline)
            parent = load_driving_controller(initial, graph, Track.shanghai())
            torch.set_num_threads(threads)
            for candidate, fit in distill_readout(
                parent,
                obs,
                targets,
                episodes,
                snapshots=tuple(args.snapshots),
                learning_rate=args.learning_rate,
                seed=args.seed,
                on_epoch=lambda epoch: store.record_epoch(baseline["epochs_trained"] + epoch),
            ):
                epoch = baseline["epochs_trained"] + fit["epoch"]
                candidate.training_metadata.update(
                    selected_global_epoch=epoch,
                    parent_global_epoch=baseline["selected_global_epoch"],
                    initial_checkpoint_sha256=baseline["checkpoint_sha256"],
                    data_sha256=report["dataset_sha256"],
                    teacher_config=report["teacher_config"],
                    teacher_plan_sha256=report["teacher_plan_sha256"],
                )
                path = args.output / f"epoch-{epoch:08d}.pt"
                candidate.save(path)
                canonical = measured_evaluation(
                    (str(path), False, args.validation_seed, args.workers)
                )
                report["candidates"].append({"path": str(path), "fit": fit, "canonical": canonical})
                report["wall_seconds"] = time.perf_counter() - started
                write_report(args.output / "report.json", report)
                print(
                    {"epoch": epoch, "fit": fit, "driving_score": driving_score(canonical)},
                    flush=True,
                )
                torch.set_num_threads(threads)
            promising = sorted(
                (
                    row
                    for row in report["candidates"]
                    if driving_score(row["canonical"]) > driving_score(baseline["evaluation"])
                ),
                key=lambda row: driving_score(row["canonical"]),
                reverse=True,
            )[:3]
            if promising:
                parent_validation = measured_evaluation(
                    (str(initial), True, args.validation_seed, args.workers)
                )
                report["parent_validation"] = parent_validation
                for row in promising:
                    validation = measured_evaluation(
                        (row["path"], True, args.validation_seed, args.workers)
                    )
                    row["validation"] = validation
                    if eligible(
                        row["canonical"], validation, baseline["evaluation"], parent_validation
                    ):
                        report["promoted"] = store.consider(
                            Path(row["path"]),
                            row["canonical"],
                            baseline["epochs_trained"] + row["fit"]["epoch"],
                        )
                        break
            report.update(
                status="complete",
                global_best=deepcopy(store.state),
                wall_seconds=time.perf_counter() - started,
            )
            write_report(args.output / "report.json", report)
    finally:
        torch.set_num_threads(threads)


if __name__ == "__main__":
    main()
