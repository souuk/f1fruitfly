"""Reproducible CPU sensor, simulation, probe, and offscreen-rendering measurements."""

from __future__ import annotations

import argparse
import ast
import json
import platform
import statistics
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from flydriver.environment import DrivingEnv
from flydriver.learning import track_id
from flydriver.probe import NeuralProbe
from flydriver.track import Track
from flydriver.viewer import RaceView


def measure(operation, iterations):
    for index in range(20):
        operation(index)
    samples = []
    for index in range(iterations):
        start = perf_counter()
        operation(index)
        samples.append((perf_counter() - start) * 1000)
    return {
        "median_ms": statistics.median(samples),
        "p95_ms": float(np.percentile(samples, 95)),
        "mean_ms": statistics.mean(samples),
    }


def benchmark(iterations=200):
    torch.set_num_threads(1)
    track = Track.shanghai()
    positions, headings = track.sample(np.linspace(0, track.length, iterations, endpoint=False))
    env = DrivingEnv(track=track)
    observation, _ = env.reset(seed=7)
    probe = NeuralProbe()
    view = RaceView(headless=True)
    try:
        # Populate the full history: an empty dashboard understates sustained rendering cost.
        for _ in range(360):
            env.step([0, 0])
            view._update_neurons(env, probe.observe(observation))
            view.history.append((0.0, 0.0))

        def raycast(index):
            index %= len(positions)
            return track.raycast(positions[index], float(headings[index]))

        def draw(_):
            view.draw(env, neural=probe.observe(observation))

        def frame(_):
            observation, *_ = env.step([0, 0])
            view.draw(env, neural=probe.observe(observation))

        return {
            "track_id": track_id(track),
            "environment": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pytorch": torch.__version__,
                "platform": platform.platform(),
                "processor": platform.processor(),
                "torch_threads": torch.get_num_threads(),
            },
            "iterations": iterations,
            "workload": {
                "track_segments": len(track.center),
                "boundary_segments": len(track.boundary_start),
                "rays": 17,
                "window": [1440, 900],
                "history_samples": 360,
            },
            "raycast": measure(raycast, iterations),
            "environment_step": measure(lambda _: env.step([0, 0]), iterations),
            "probe": measure(lambda _: probe.observe(observation), iterations),
            "offscreen_probe_draw": measure(draw, iterations),
            "probe_step_and_draw": measure(frame, iterations),
            "limitations": (
                "CPU wall-clock microbenchmarks, 20 warmups per workload. Rays sample the "
                "entire centerline. Simulation and rendering use a stationary car at the "
                "start, full history, and no window presentation or FPS cap. Combined workload "
                "uses one 30 Hz action per frame; this is not a live FPS or PPO benchmark."
            ),
        }
    finally:
        view.close()
        env.close()


def compare(reference, iterations):
    """Alternate original and current hot paths in one process to limit timing drift."""
    from flydriver import track, viewer

    baseline, current = [], []
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", reference + "^{commit}"], encoding="utf-8"
    ).strip()
    for module, class_name, names in (
        (track, "Track", ("raycast",)),
        (viewer, "RaceView", ("_scene", "_neurons")),
    ):
        path = "src/flydriver/" + module.__name__.split(".")[-1] + ".py"
        source = subprocess.check_output(["git", "show", f"{commit}:{path}"], encoding="utf-8")
        tree = ast.parse(source)
        klass = next(
            node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name
        )
        for name in names:
            method = next(
                node
                for node in klass.body
                if isinstance(node, ast.FunctionDef) and node.name == name
            )
            namespace = dict(vars(module))
            exec(compile(ast.Module(body=[method], type_ignores=[]), path, "exec"), namespace)
            target = getattr(module, class_name)
            baseline.append((target, name, namespace[name]))
            current.append((target, name, getattr(target, name)))
    runs = {"before": [], "after": []}
    try:
        for label in ("before", "after", "after", "before", "before", "after"):
            for target, name, method in baseline if label == "before" else current:
                setattr(target, name, method)
            runs[label].append(benchmark(iterations))
    finally:
        for target, name, method in current:
            setattr(target, name, method)
    results = {}
    for workload in (
        "raycast",
        "environment_step",
        "probe",
        "offscreen_probe_draw",
        "probe_step_and_draw",
    ):
        before = statistics.median(run[workload]["median_ms"] for run in runs["before"])
        after = statistics.median(run[workload]["median_ms"] for run in runs["after"])
        results[workload] = {
            "before_median_ms": before,
            "after_median_ms": after,
            "speedup": before / after,
            "reduction_percent": (1 - after / before) * 100,
        }
    return {
        "baseline_commit": commit,
        "method": (
            "One process, one PyTorch CPU thread; before/after/after/before/before/after; "
            f"{iterations} samples and 20 warmups per workload per run; "
            "median of three run medians. "
            "Baseline raycast and drawing methods loaded from the baseline commit; "
            "all other code identical."
        ),
        "results": results,
        "runs": runs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--compare-ref", help="Compare hot paths with a trusted local Git revision")
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    result = (
        compare(args.compare_ref, args.iterations)
        if args.compare_ref
        else benchmark(args.iterations)
    )
    output = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(output, encoding="utf-8")
    print(output, end="")
