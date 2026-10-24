"""Fit small, joint teacher-directed steps and keep only gated driving improvements."""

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
    collect_demonstrations,
    driving_score,
    load_demonstrations,
    load_driving_controller,
    write_report,
)
from flydriver.racing import DEFAULT_RACING_PLAN
from flydriver.readout_refinement import refine_bounded_readout
from flydriver.resources import training_thread_count
from flydriver.track import SHANGHAI_TRACK_ID, Track


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261210)
    args = parser.parse_args()
    threads = training_thread_count()
    if args.output.exists() or not 1 <= args.workers <= threads:
        raise ValueError("Use fresh output and workers within the CPU budget")
    args.output.mkdir(parents=True)
    (args.output / "runner.txt").write_bytes(Path(__file__).read_bytes())
    graph = load_graph()
    store = BestPolicyStore(graph)
    started = time.perf_counter()
    report = {
        "track_id": SHANGHAI_TRACK_ID,
        "method": "bounded_teacher_readout_ridge_search",
        "candidates": [],
        "promoted": False,
        "status": "collecting",
        "training_threads": threads,
        "inference_workers": args.workers,
        "collection_seed": args.seed,
        "validation_seed": args.seed + 1,
    }
    try:
        with store.training_session():
            baseline = deepcopy(store.state)
            report["initial_best"] = baseline
            initial = args.output / "initial.pt"
            initial.write_bytes(store.checkpoint.read_bytes())
            write_report(args.output / "initial.json", baseline)
            raw = args.output / "observations.npz"
            collection = collect_demonstrations(
                raw,
                graph,
                laps=2,
                sections=0,
                seed=args.seed,
                teacher_plan=DEFAULT_RACING_PLAN,
                rollout_checkpoint=initial,
                policy_laps=2,
                policy_lap_seconds=600,
            )
            write_report(args.output / "collection.json", collection)
            if not all(row["complete_lap"] for row in collection["episodes"]):
                raise ValueError("Source teacher and neural laps must complete")
            obs, targets, episodes, _ = load_demonstrations(raw, graph)
            mask = episodes >= 2
            obs, targets = obs[mask], targets[mask]
            report["source_samples"] = len(obs)
            report["dataset_sha256"] = hashlib.sha256(raw.read_bytes()).hexdigest()
            parent = load_driving_controller(initial, graph, Track.shanghai())
            epoch = baseline["epochs_trained"] + 1
            for steer in (0.0, 0.0005, 0.002):
                for pedal in (0.05, 0.15):
                    for ridge in (0.01, 0.1):
                        torch.set_num_threads(threads)
                        candidate, fit = refine_bounded_readout(
                            parent,
                            obs,
                            targets,
                            logit_limits=(steer, pedal),
                            ridge=ridge,
                        )
                        candidate.training_metadata.update(
                            selected_global_epoch=epoch,
                            epoch_unit="completed_closed_form_refinement_round",
                            parent_global_epoch=baseline["selected_global_epoch"],
                            initial_checkpoint_sha256=baseline["checkpoint_sha256"],
                            teacher_plan_sha256=collection["teacher_plan_sha256"],
                            teacher_config=collection["teacher_config"],
                            data_sha256=report["dataset_sha256"],
                            fitness_probes=12,
                        )
                        path = args.output / f"candidate-{len(report['candidates']):02d}.pt"
                        candidate.save(path)
                        canonical = measured_evaluation(
                            (str(path), False, args.seed + 1, args.workers)
                        )
                        report["candidates"].append(
                            {"path": str(path), "fit": fit, "canonical": canonical}
                        )
                        report["wall_seconds"] = time.perf_counter() - started
                        write_report(args.output / "report.json", report)
                        print({"fit": fit, "score": driving_score(canonical)}, flush=True)
            store.record_epoch(epoch)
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
                    (str(initial), True, args.seed + 1, args.workers)
                )
                report["parent_validation"] = parent_validation
                for row in promising:
                    validation = measured_evaluation(
                        (row["path"], True, args.seed + 1, args.workers)
                    )
                    row["validation"] = validation
                    if eligible(
                        row["canonical"], validation, baseline["evaluation"], parent_validation
                    ):
                        report["promoted"] = store.consider(
                            Path(row["path"]), row["canonical"], epoch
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
