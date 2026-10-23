"""Measure CPU training threads on the real Shanghai curriculum without publishing weights."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

from flydriver.best_policy import BestPolicyStore
from flydriver.graph import load_graph
from flydriver.learning import load_demonstrations, load_driving_controller, track_id, write_report
from flydriver.resources import available_cpu_count, training_thread_count
from flydriver.track import Track


def benchmark(data, *, thread_counts=None, epochs=3, warmup_epochs=1, passes=2, batch_size=512):
    if epochs < 1 or warmup_epochs < 0 or passes < 1 or batch_size < 1:
        raise ValueError(
            "Measured epochs, passes and batch size must be positive; warmup nonnegative"
        )
    available = available_cpu_count()
    counts = sorted(
        set(
            thread_counts or [1, *[n for n in (2, 4, 8) if n <= available], training_thread_count()]
        )
    )
    for count in counts:
        training_thread_count(threads=count)
    graph, track = load_graph(), Track.shanghai()
    checkpoint = BestPolicyStore(graph).checkpoint
    observations, targets, episode_ids, _ = load_demonstrations(data, graph, track)
    rng = np.random.default_rng(7)
    ids = rng.permutation(np.unique(episode_ids))
    validation = np.isin(episode_ids, ids[: max(1, len(ids) // 5)])
    indices = np.flatnonzero(~validation)
    mean = observations[~validation].mean(axis=0)
    scale = np.maximum(observations[~validation].std(axis=0), 0.02)
    x, y = torch.from_numpy((observations - mean) / scale), torch.from_numpy(targets)
    base = load_driving_controller(checkpoint, graph, track)
    with torch.no_grad():
        base.encoder.bias.add_(base.encoder.weight @ torch.from_numpy(mean))
        base.encoder.weight.mul_(torch.from_numpy(scale))
    weights = torch.tensor([64.0, 1.0])
    results = []
    for pass_index in range(passes):
        for count in counts if pass_index % 2 == 0 else reversed(counts):
            torch.set_num_threads(count)
            model = copy.deepcopy(base)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.0007)
            local_rng = np.random.default_rng(7)
            local_rng.permutation(np.unique(episode_ids))
            samples, cpu_samples = [], []
            for epoch in range(warmup_epochs + epochs):
                wall, cpu = time.perf_counter(), time.process_time()
                model.train()
                permutation = local_rng.permutation(indices)
                for begin in range(0, len(permutation), batch_size):
                    selected = permutation[begin : begin + batch_size]
                    loss = ((model(x[selected]) - y[selected]).square() * weights).mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    optimizer.step()
                    if model.edge_log_gain is not None:
                        with torch.no_grad():
                            model.edge_log_gain.clamp_(-2, 2)
                model.eval()
                with torch.no_grad():
                    final_loss = float(
                        ((model(x[validation]) - y[validation]).square() * weights).mean()
                    )
                elapsed, cpu_elapsed = time.perf_counter() - wall, time.process_time() - cpu
                if epoch >= warmup_epochs:
                    samples.append(elapsed)
                    cpu_samples.append(cpu_elapsed / elapsed / (os.cpu_count() or 1) * 100)
            result = {
                "pass": pass_index + 1,
                "threads": count,
                "median_epoch_seconds": statistics.median(samples),
                "process_cpu_percent_of_machine": statistics.mean(cpu_samples),
                "final_validation_weighted_loss": final_loss,
                "epoch_seconds": samples,
            }
            results.append(result)
            print(json.dumps(result), file=sys.stderr, flush=True)
    return {
        "track_id": track_id(track),
        "graph_id": graph.graph_id,
        "scope": "Training-only CPU benchmark; no model publication or global epoch ledger updates",
        "data_sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "batch_size": batch_size,
        "seed": 7,
        "learning_rate": 0.0007,
        "training_samples": len(indices),
        "validation_samples": int(validation.sum()),
        "warmup_epochs": warmup_epochs,
        "measured_epochs_per_pass": epochs,
        "passes": passes,
        "results": results,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "processor": platform.processor(),
            "platform": platform.platform(),
            "logical_cpus": os.cpu_count(),
            "available_logical_cpus": available,
        },
        "limitations": (
            "Each configuration starts from identical weights and repeats the same data order. "
            "Includes optimizer updates and held-out prediction loss, excludes driving checks, "
            "checkpoint I/O, preprocessing and startup. CPU share is process CPU time divided by "
            "wall time and logical CPU count, not a Task Manager measurement or hard quota. "
            "Alternating forward/reverse passes reduce timing-order bias. Floating-point reduction "
            "order varies with thread count; training is not bitwise identical across counts."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("data/demonstrations/visible-recovery.npz")
    )
    parser.add_argument("--threads", type=int, nargs="+")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = benchmark(
        args.data,
        thread_counts=args.threads,
        epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        passes=args.passes,
        batch_size=args.batch_size,
    )
    if args.report:
        write_report(args.report, result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
