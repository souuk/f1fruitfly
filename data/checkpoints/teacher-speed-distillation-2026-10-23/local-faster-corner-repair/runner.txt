"""Repair a faster actor's late corner using local teacher rescues and prefix anchors."""

from __future__ import annotations

import argparse
import hashlib
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from collect_failure_recoveries import collect
from refine_policy_bias import eligible, measured_evaluation
from torch import nn

from flydriver.best_policy import BestPolicyStore
from flydriver.environment import DrivingEnv
from flydriver.graph import load_graph
from flydriver.learning import (
    driving_score,
    full_lap_starts,
    load_demonstrations,
    load_driving_controller,
    write_report,
)
from flydriver.readout_refinement import (
    corrected_actor,
    mixed_logit_delta,
    readout_features,
    solve_readout_delta,
)
from flydriver.resources import training_thread_count
from flydriver.track import SHANGHAI_TRACK_ID, Track


@torch.inference_mode()
def protected_anchors(checkpoint, graph, lower, upper):
    env = DrivingEnv(track=Track.shanghai(), max_seconds=600)
    model = load_driving_controller(checkpoint, graph, env.track)
    anchors = []
    try:
        for start in full_lap_starts(2):
            obs, _ = env.reset(options=start)
            while not env.done:
                route = env.tracker.high_water * env.track.length
                if route < lower or route > upper:
                    anchors.append(obs.copy())
                obs, _, _, _, _ = env.step(model(torch.from_numpy(obs)).numpy())
            if not env.tracker.complete:
                raise ValueError("The protected anchor source must complete both laps")
    finally:
        env.close()
    return np.asarray(anchors, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--failed-checkpoint", type=Path, required=True)
    parser.add_argument("--teacher-plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--window-from", type=float, default=4700)
    parser.add_argument("--window-to", type=float, default=5350)
    args = parser.parse_args()
    threads = training_thread_count()
    if (
        args.output.exists()
        or not 1 <= args.workers <= threads
        or not 0 <= args.window_from < args.window_to <= 5451
    ):
        raise ValueError("Use fresh output, a valid route window and workers within the CPU budget")
    args.output.mkdir(parents=True)
    (args.output / "runner.txt").write_bytes(Path(__file__).read_bytes())
    graph = load_graph()
    store = BestPolicyStore(graph)
    report = {
        "track_id": SHANGHAI_TRACK_ID,
        "method": "local_teacher_corner_rescues_with_prefix_anchors",
        "candidates": [],
        "status": "collecting",
        "promoted": False,
    }
    started = time.perf_counter()
    try:
        with store.training_session():
            baseline = deepcopy(store.state)
            report["initial_best"] = baseline
            initial = args.output / "initial.pt"
            initial.write_bytes(store.checkpoint.read_bytes())
            (args.output / "failed-source.pt").write_bytes(args.failed_checkpoint.read_bytes())
            write_report(args.output / "initial.json", baseline)
            correction_path = args.output / "corrections.npz"
            collection = collect(
                args.failed_checkpoint,
                correction_path,
                attempts=4,
                teacher_plan=args.teacher_plan,
                seed=20261212,
            )
            obs, targets, episodes, _ = load_demonstrations(correction_path, graph)
            retained = [i for i, row in enumerate(collection["episodes"]) if row.get("accepted")]
            mask = np.isin(episodes, retained)
            obs, targets = obs[mask], targets[mask]
            if len(obs) < 100:
                raise ValueError("The teacher did not provide enough successful rescue labels")
            anchors = protected_anchors(initial, graph, args.window_from, args.window_to)
            np.savez_compressed(args.output / "anchors.npz", observations=anchors)
            parent = load_driving_controller(args.failed_checkpoint, graph, Track.shanghai())
            torch.set_num_threads(threads)
            x, a = readout_features(parent, obs), readout_features(parent, anchors)
            head = (
                parent.readout[-1] if isinstance(parent.readout, nn.Sequential) else parent.readout
            )
            weights = torch.cat(
                (head.weight.detach().double(), head.bias.detach().double()[:, None]), dim=1
            )
            logits = x @ weights.T
            epoch = baseline["epochs_trained"] + 1
            report.update(
                rescue_samples=len(obs),
                anchor_samples=len(anchors),
                teacher_plan_sha256=hashlib.sha256(args.teacher_plan.read_bytes()).hexdigest(),
                failed_source_sha256=hashlib.sha256(
                    args.failed_checkpoint.read_bytes()
                ).hexdigest(),
                correction_sha256=hashlib.sha256(correction_path.read_bytes()).hexdigest(),
                anchor_window_m=[args.window_from, args.window_to],
            )
            for mix in (0.001, 0.01, 0.1):
                for anchor in (1.0, 10.0):
                    torch.set_num_threads(threads)
                    delta = solve_readout_delta(
                        x,
                        mixed_logit_delta(logits, targets, mix),
                        a,
                        anchor_weight=anchor,
                        ridge=0.01,
                    )
                    config = {"mix": mix, "anchor_weight": anchor, "ridge": 0.01}
                    candidate = corrected_actor(
                        parent,
                        delta,
                        {
                            **config,
                            "selected_global_epoch": epoch,
                            "parent_global_epoch": baseline["selected_global_epoch"],
                            "epoch_unit": "completed_closed_form_refinement_round",
                            "fitness_probes": 6,
                            "teacher_plan_sha256": report["teacher_plan_sha256"],
                            "teacher_config": collection["teacher_config"],
                            "data_sha256": report["correction_sha256"],
                        },
                    )
                    path = args.output / f"candidate-{len(report['candidates']):02d}.pt"
                    candidate.save(path)
                    canonical = measured_evaluation((str(path), False, 20261213, args.workers))
                    report["candidates"].append(
                        {"path": str(path), "config": config, "canonical": canonical}
                    )
                    report["wall_seconds"] = time.perf_counter() - started
                    write_report(args.output / "report.json", report)
                    print({"config": config, "score": driving_score(canonical)}, flush=True)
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
                baseline_validation = measured_evaluation(
                    (str(initial), True, 20261213, args.workers)
                )
                report["parent_validation"] = baseline_validation
                for row in promising:
                    validation = measured_evaluation((row["path"], True, 20261213, args.workers))
                    row["validation"] = validation
                    if eligible(
                        row["canonical"], validation, baseline["evaluation"], baseline_validation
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
