"""Bounded pedal-only neural fits, preserving steering and both publication gates."""

from __future__ import annotations

import argparse
import hashlib
import math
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
from flydriver.readout_refinement import refine_pedal_readout
from flydriver.resources import training_thread_count
from flydriver.track import SHANGHAI_TRACK_ID, Track


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--validation-seed", type=int, default=20261225)
    parser.add_argument("--mixes", type=float, nargs="+", default=[0.03, 0.1, 0.3])
    parser.add_argument("--ridges", type=float, nargs="+", default=[0.0001, 0.01])
    parser.add_argument("--objective", choices=["logits", "actions"], default="logits")
    args = parser.parse_args()
    threads = training_thread_count()
    if not 1 <= args.workers <= threads or args.output.exists():
        raise ValueError("Use fresh output and workers within the default 75% CPU pool")
    if (
        any(not math.isfinite(value) or not 0 < value <= 1 for value in args.mixes)
        or any(not math.isfinite(value) or value <= 0 for value in args.ridges)
        or len(set(args.mixes)) != len(args.mixes)
        or len(set(args.ridges)) != len(args.ridges)
    ):
        raise ValueError("Use distinct finite mixes in (0, 1] and positive finite ridges")
    probes = len(args.mixes) * len(args.ridges)
    graph = load_graph()
    observations, targets, _, data = load_demonstrations(args.dataset, graph)
    store = BestPolicyStore(graph)
    report = {
        "track_id": SHANGHAI_TRACK_ID,
        "graph_id": graph.graph_id,
        "method": "pedal_only_readout_ridge_search",
        "data_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "teacher_config": data.get("teacher_config"),
        "teacher_plan_sha256": data.get("teacher_plan_sha256"),
        "validation_seed": args.validation_seed,
        "workers": args.workers,
        "training_threads": threads,
        "mixes": args.mixes,
        "ridges": args.ridges,
        "fitness_probes": probes,
        "fit_objective": args.objective,
        "candidates": [],
        "promoted": False,
        "status": "running",
    }
    args.output.mkdir(parents=True)
    started = time.perf_counter()
    try:
        with store.training_session():
            baseline = deepcopy(store.state)
            report["initial_best"] = baseline
            initial = args.output / "initial.pt"
            initial.write_bytes(store.checkpoint.read_bytes())
            write_report(args.output / "initial.json", baseline)
            parent = load_driving_controller(initial, graph, Track.shanghai())
            epoch = baseline["epochs_trained"] + 1
            for mix in args.mixes:
                for ridge in args.ridges:
                    torch.set_num_threads(threads)
                    candidate, fit = refine_pedal_readout(
                        parent,
                        observations,
                        targets,
                        mix=mix,
                        ridge=ridge,
                        objective=args.objective,
                    )
                    candidate.training_metadata.update(
                        epochs=1,
                        epoch_unit="completed_closed_form_refinement_round",
                        optimization_method="ridge_solve",
                        fitness_probes=probes,
                        parent_training_method=parent.training_metadata.get("method"),
                        selected_global_epoch=epoch,
                        parent_global_epoch=baseline["selected_global_epoch"],
                        initial_checkpoint_sha256=baseline["checkpoint_sha256"],
                        data_sha256=report["data_sha256"],
                        teacher_config=report["teacher_config"],
                        teacher_plan_sha256=report["teacher_plan_sha256"],
                    )
                    for inherited in (
                        "learning_rate",
                        "batch_size",
                        "steering_loss_weight",
                        "scheduler",
                        "selected_epoch",
                        "global_epoch_offset",
                    ):
                        candidate.training_metadata.pop(inherited, None)
                    path = args.output / f"candidate-{len(report['candidates']):02d}.pt"
                    candidate.save(path)
                    canonical = measured_evaluation(
                        (str(path), False, args.validation_seed, args.workers)
                    )
                    report["candidates"].append(
                        {"path": str(path), "fit": fit, "canonical": canonical}
                    )
                    report["wall_seconds"] = time.perf_counter() - started
                    write_report(args.output / "report.json", report)
                    print(
                        {
                            "candidate": len(report["candidates"]),
                            "fit": fit,
                            "canonical_score": driving_score(canonical),
                        },
                        flush=True,
                    )
            # One completed closed-form refinement round, distinct from fitness probes
            # or ordinary dataset epochs, follows the existing refinement ledger rule.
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
                            Path(row["path"]), row["canonical"], epoch
                        )
                        break
            report["global_best"] = deepcopy(store.state)
            report["status"] = "complete"
            report["wall_seconds"] = time.perf_counter() - started
            write_report(args.output / "report.json", report)
    finally:
        torch.set_num_threads(threads)


if __name__ == "__main__":
    main()
