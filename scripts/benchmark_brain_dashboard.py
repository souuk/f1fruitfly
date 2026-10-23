"""Measure the actual bundled policy's diagnostics and offscreen brain dashboard."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from flydriver.controller import FlyController
from flydriver.environment import DrivingEnv
from flydriver.graph import load_graph
from flydriver.learning import track_id
from flydriver.probe import NeuralProbe
from flydriver.viewer import RaceView


def measure(operation, iterations):
    for _ in range(20):
        operation()
    samples = []
    for _ in range(iterations):
        start = perf_counter()
        operation()
        samples.append((perf_counter() - start) * 1000)
    return {
        "median_ms": float(np.median(samples)),
        "p95_ms": float(np.percentile(samples, 95)),
    }


def benchmark(iterations):
    torch.set_num_threads(1)
    checkpoint = Path("src/flydriver/assets/imitation.pt")
    graph = load_graph()
    controller = FlyController.load(checkpoint, graph)
    probe = NeuralProbe(controller)
    env = DrivingEnv()
    observation, _ = env.reset(seed=7)
    sample = probe.observe(observation)
    view = RaceView(headless=True)
    try:
        for _ in range(360):
            if not env.done:
                observation, *_ = env.step(sample.readout)
                sample = probe.observe(observation)
            view.draw(env, neural=sample)

        def inference():
            with torch.inference_mode():
                controller.forward_with_activity(torch.from_numpy(observation))

        results = {
            "policy_inference_with_rounds": measure(inference, iterations),
            "policy_with_decision_diagnostics": measure(
                lambda: probe.observe(observation), iterations
            ),
            "offscreen_full_dashboard": measure(lambda: view.draw(env, neural=sample), iterations),
            "offscreen_brain_only": measure(
                lambda: view.brain.draw(view, view.brain.rect), iterations
            ),
        }
        return {
            "track_id": track_id(env.track),
            "graph_id": graph.graph_id,
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "torch_threads": torch.get_num_threads(),
            "iterations": iterations,
            "warmups_per_workload": 20,
            "window": [view.width, view.height],
            "history_samples": len(view.neural_history),
            "results": results,
            "limitations": (
                "CPU wall-clock microbenchmark after 360 actual bundled-policy decisions; "
                "frozen real observation, current snapshot, and history for all measurements. "
                "No display presentation, event handling, vsync, or live FPS claim. "
                "Both inference workloads use identical weights, observation, single-thread "
                "PyTorch and capture propagation rounds. No training or checkpoint promotion."
            ),
        }
    finally:
        view.close()
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    result = json.dumps(benchmark(args.iterations), indent=2) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(result, encoding="utf-8")
    print(result, end="")
