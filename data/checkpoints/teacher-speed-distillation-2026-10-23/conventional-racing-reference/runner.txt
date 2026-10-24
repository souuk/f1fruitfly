"""Diagnostic conventional-network control for the faster-teacher learning problem.

This reference is never eligible for the persistent best-fly store or playback.
"""

from __future__ import annotations

import argparse
import hashlib
import multiprocessing
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

from flydriver.environment import DrivingEnv
from flydriver.graph import load_graph
from flydriver.learning import full_lap_starts, load_demonstrations, rollout, write_report
from flydriver.resources import training_thread_count
from flydriver.track import SHANGHAI_TRACK_ID, Track


def make_network():
    return nn.Sequential(
        nn.Linear(20, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, 2), nn.Tanh()
    )


def reference_rollout(job):
    path, start = job
    torch.set_num_threads(1)
    saved = torch.load(path, weights_only=True)
    model = make_network().eval()
    model.load_state_dict(saved["state_dict"])
    env = DrivingEnv(track=Track.shanghai(), max_seconds=600)

    @torch.inference_mode()
    def policy(observation):
        return model((torch.from_numpy(observation) - saved["mean"]) / saved["scale"]).numpy()

    try:
        return rollout(env, policy, start)
    finally:
        env.close()


def evaluate_reference(path, workers):
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        runs = list(pool.map(reference_rollout, [(path, start) for start in full_lap_starts(10)]))
    times = [run["lap_time_seconds"] for run in runs if run["lap_complete"]]
    return {
        "track_id": SHANGHAI_TRACK_ID,
        "driver": "diagnostic_conventional_sensor_only",
        "task": "full_laps",
        "runs": runs,
        "max_seconds": 600,
        "completion_rate": len(times) / len(runs),
        "median_valid_lap_time_seconds": float(np.median(times)) if times else None,
        "mean_route_distance_reached_m": float(
            np.mean([r["route_distance_reached_m"] for r in runs])
        ),
        "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    threads = training_thread_count()
    if args.output.exists() or not 1 <= args.workers <= threads or args.epochs < 1:
        raise ValueError("Use a fresh output and positive epochs/workers within the CPU budget")
    args.output.mkdir(parents=True)
    (args.output / "runner.txt").write_bytes(Path(__file__).read_bytes())
    torch.manual_seed(157)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(157)
    observations, actions, episodes, metadata = load_demonstrations(args.dataset, load_graph())
    shuffled = rng.permutation(np.unique(episodes))
    validation_ids = shuffled[: max(1, len(shuffled) // 5)]
    validation = np.isin(episodes, validation_ids)
    indices = np.flatnonzero(~validation)
    mean = torch.from_numpy(observations[~validation].mean(0))
    scale = torch.from_numpy(np.maximum(observations[~validation].std(0), 0.02))
    x = (torch.from_numpy(observations) - mean) / scale
    y = torch.from_numpy(actions)
    model = make_network()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.0001)
    weights = torch.tensor([64.0, 1.0])
    report = {
        "track_id": SHANGHAI_TRACK_ID,
        "method": "diagnostic_conventional_teacher_reference",
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "teacher_plan_sha256": metadata.get("teacher_plan_sha256"),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "training_threads": threads,
        "inference_workers": args.workers,
        "seed": 157,
        "validation_episode_ids": validation_ids.tolist(),
        "train_samples": len(indices),
        "validation_samples": int(validation.sum()),
        "learning_rate": 0.001,
        "batch_size": 512,
        "steering_loss_weight": 64,
        "scheduler": "cosine_to_one_tenth_learning_rate",
        "epochs": args.epochs,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "status": "running",
        "history": [],
        "candidates": [],
        "eligible_for_best_fly": False,
    }
    started = time.perf_counter()
    try:
        for epoch in range(1, args.epochs + 1):
            model.train()
            permutation = rng.permutation(indices)
            total = 0.0
            for begin in range(0, len(permutation), 512):
                batch = permutation[begin : begin + 512]
                loss = ((model(x[batch]) - y[batch]).square() * weights).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                total += float(loss.detach()) * len(batch)
            model.eval()
            with torch.inference_mode():
                errors = (model(x[validation]) - y[validation]).square().mean(0)
            if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
                report["history"].append(
                    {
                        "epoch": epoch,
                        "train_weighted_mse": total / len(indices),
                        "validation_action_mse": errors.tolist(),
                        "validation_weighted_mse": float((errors * weights).mean()),
                    }
                )
            if epoch in (100, 200, args.epochs):
                path = args.output / f"reference-{epoch:05d}.pt"
                torch.save({"state_dict": model.state_dict(), "mean": mean, "scale": scale}, path)
                measured = evaluate_reference(path, args.workers)
                report["candidates"].append(
                    {"epoch": epoch, "path": str(path), "evaluation": measured}
                )
                print(
                    {
                        "epoch": epoch,
                        "completion": measured["completion_rate"],
                        "median": measured["median_valid_lap_time_seconds"],
                        "distance": measured["mean_route_distance_reached_m"],
                    },
                    flush=True,
                )
                torch.set_num_threads(threads)
            scheduler.step()
            if epoch % 50 == 0:
                report["wall_seconds"] = time.perf_counter() - started
                write_report(args.output / "report.json", report)
        report["status"] = "complete"
    finally:
        torch.set_num_threads(threads)
        report["wall_seconds"] = time.perf_counter() - started
        write_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
