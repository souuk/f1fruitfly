"""Bounded neural-head refinement with canonical selection and a separate robustness gate."""

from __future__ import annotations

import argparse
import hashlib
import io
import multiprocessing
import signal
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stderr
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from flydriver.best_policy import BestPolicyStore
from flydriver.environment import DrivingEnv
from flydriver.graph import load_graph
from flydriver.learning import (
    driving_score,
    evaluate,
    load_driving_controller,
    rollout,
    write_report,
)
from flydriver.resources import training_thread_count
from flydriver.track import SHANGHAI_TRACK_ID, Track


def perturb_bias(parent, steering, pedal, epoch):
    if not np.isfinite([steering, pedal]).all() or max(abs(steering), abs(pedal)) > 0.02:
        raise ValueError("Refinement offsets must be finite and within 0.02 logit units")
    actor = deepcopy(parent).eval()
    head = actor.readout[-1] if isinstance(actor.readout, nn.Sequential) else actor.readout
    with torch.no_grad():
        head.bias.add_(torch.tensor([steering, pedal]))
    actor.training_metadata = {
        **parent.training_metadata,
        "method": "bounded_readout_bias_refinement",
        "selected_global_epoch": epoch,
        "parent_global_epoch": parent.training_metadata.get("selected_global_epoch"),
        "readout_bias_delta": [steering, pedal],
    }
    return actor


def offsets():
    result = []
    for amount in (0.00025, 0.0005, 0.001, 0.002):
        result.extend(((amount, 0), (-amount, 0)))
    for amount in (0.002, 0.005, 0.01, 0.02):
        result.extend(((0, amount), (0, -amount)))
    result.extend((steering, pedal) for steering in (-0.001, 0.001) for pedal in (-0.005, 0.005))
    return result


def robustness_starts(seed=20261025):
    rng = np.random.default_rng(seed)
    return [
        {
            "lateral_offset": float(rng.uniform(-1.5, 1.5)),
            "heading_offset": float(rng.uniform(-0.05, 0.05)),
        }
        for _ in range(20)
    ]


def worker_setup():
    torch.set_num_threads(1)
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def measured_evaluation(job):
    path, held_out, *options = job
    seed = options[0] if options else 20261025
    workers = options[1] if len(options) > 1 else 1
    path = Path(path)
    torch.set_num_threads(1)
    if not held_out:
        with redirect_stderr(io.StringIO()):
            return evaluate(load_graph(), path, runs=10, max_seconds=600, workers=workers)
    env = DrivingEnv(track=Track.shanghai(), max_seconds=600)
    model = load_driving_controller(path, load_graph(), env.track)

    @torch.inference_mode()
    def policy(observation):
        return model(torch.from_numpy(observation)).numpy()

    try:
        if workers > 1:
            from flydriver.evaluation_workers import parallel_rollouts

            results = parallel_rollouts(
                load_graph(), path, robustness_starts(seed), workers=workers, max_seconds=600
            )
        else:
            results = [rollout(env, policy, start) for start in robustness_starts(seed)]
    finally:
        env.close()
    lap_times = [r["lap_time_seconds"] for r in results if r["lap_complete"]]
    return {
        "track_id": SHANGHAI_TRACK_ID,
        "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "task": "independent_perturbed_starts",
        "start_seed": seed,
        "max_seconds": 600,
        "runs": results,
        "completion_rate": len(lap_times) / len(results),
        "mean_route_distance_reached_m": float(
            np.mean([r["route_distance_reached_m"] for r in results])
        ),
        "median_valid_lap_time_seconds": float(np.median(lap_times)) if lap_times else None,
    }


def eligible(canonical, held_out, baseline_canonical, baseline_held_out):
    return driving_score(canonical) > driving_score(baseline_canonical) and driving_score(
        held_out
    ) >= driving_score(baseline_held_out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cpu-percent", type=float, default=75)
    parser.add_argument("--audit-checkpoint", action="append", help="NAME=PATH for audit-only mode")
    parser.add_argument("--audit-seed", type=int, default=20261026)
    args = parser.parse_args()
    threads = training_thread_count(cpu_percent=args.cpu_percent)
    if not 1 <= args.workers <= threads:
        raise ValueError("Workers must fit the requested logical CPU budget")
    if args.output.exists():
        raise ValueError("Choose a new refinement output directory")
    args.output.mkdir(parents=True)
    started = time.perf_counter()
    if args.audit_checkpoint:
        try:
            named = [item.split("=", 1) for item in args.audit_checkpoint]
            with ProcessPoolExecutor(
                max_workers=args.workers,
                initializer=worker_setup,
                mp_context=multiprocessing.get_context("spawn"),
            ) as pool:
                measured = list(
                    pool.map(
                        measured_evaluation, [(path, True, args.audit_seed) for _, path in named]
                    )
                )
            write_report(
                args.output / "report.json",
                {
                    "track_id": SHANGHAI_TRACK_ID,
                    "task": "post_selection_audit",
                    "seed": args.audit_seed,
                    "models": dict(zip((name for name, _ in named), measured, strict=True)),
                    "wall_seconds": time.perf_counter() - started,
                },
            )
            print(
                {
                    name: result["mean_route_distance_reached_m"]
                    for (name, _), result in zip(named, measured, strict=True)
                }
            )
            return
        finally:
            torch.set_num_threads(threads)
    store = BestPolicyStore(load_graph())
    report = {
        "track_id": SHANGHAI_TRACK_ID,
        "method": "bounded_readout_bias_refinement",
        "workers": args.workers,
        "cpu_percent": args.cpu_percent,
        "candidates": [],
    }
    try:
        with store.training_session():
            baseline = deepcopy(store.state)
            parent = load_driving_controller(store.checkpoint, load_graph(), Track.shanghai())
            report["initial_best"] = baseline
            initial = args.output / "initial.pt"
            initial.write_bytes(store.checkpoint.read_bytes())
            epoch = store.state["epochs_trained"] + 1
            paths = []
            for index, (steering, pedal) in enumerate(offsets()):
                path = args.output / f"candidate-{index:02d}.pt"
                perturb_bias(parent, steering, pedal, epoch).save(path)
                paths.append(path)
            torch.set_num_threads(1)
            with ProcessPoolExecutor(
                max_workers=args.workers,
                initializer=worker_setup,
                mp_context=multiprocessing.get_context("spawn"),
            ) as pool:
                evaluations = list(pool.map(measured_evaluation, [(str(p), False) for p in paths]))
                for index, result in enumerate(evaluations):
                    report["candidates"].append(
                        {"path": str(paths[index]), "offset": offsets()[index], "canonical": result}
                    )
                promising = sorted(
                    (
                        i
                        for i, result in enumerate(evaluations)
                        if driving_score(result) > driving_score(baseline["evaluation"])
                    ),
                    key=lambda i: driving_score(evaluations[i]),
                    reverse=True,
                )[:3]
                holdouts = list(
                    pool.map(
                        measured_evaluation,
                        [(str(initial), True)] + [(str(paths[i]), True) for i in promising],
                    )
                )
            report["baseline_held_out"] = holdouts[0]
            selected = None
            for index, held_out in zip(promising, holdouts[1:], strict=True):
                report["candidates"][index]["held_out"] = held_out
                if selected is None and eligible(
                    evaluations[index], held_out, baseline["evaluation"], holdouts[0]
                ):
                    selected = index
            # One completed search round is a refinement epoch; its 20 fitness probes
            # are reported separately from PPO passes or imitation dataset epochs.
            store.record_epoch(epoch)
            report["selected_index"] = selected
            report["promoted"] = selected is not None and store.consider(
                paths[selected], evaluations[selected], epoch
            )
            report["global_best"] = deepcopy(store.state)
            report["wall_seconds"] = time.perf_counter() - started
            write_report(args.output / "report.json", report)
            print(
                {
                    "report": str(args.output / "report.json"),
                    "promoted": report["promoted"],
                    "best_epoch": store.state["selected_global_epoch"],
                    "mean_m": store.state["evaluation"]["mean_route_distance_reached_m"],
                }
            )
    finally:
        torch.set_num_threads(threads)


if __name__ == "__main__":
    main()
