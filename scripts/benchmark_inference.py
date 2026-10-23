"""Compare cached and uncached connectivity on identical real driving observations."""

from __future__ import annotations

import argparse
import hashlib
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from flydriver.best_policy import BestPolicyStore
from flydriver.environment import DrivingEnv
from flydriver.graph import load_graph
from flydriver.learning import load_driving_controller, rollout, write_report
from flydriver.track import SHANGHAI_TRACK_ID, Track


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=1000)
    args = parser.parse_args()
    if args.iterations < 1 or args.output.exists():
        raise ValueError("Choose positive iterations and a new report path")
    torch.set_num_threads(1)
    graph = load_graph()
    path = args.checkpoint or BestPolicyStore(graph).checkpoint
    model = load_driving_controller(path, graph, Track.shanghai()).eval()
    normal = model._propagation_adjacency
    implementations = {"uncached": model.effective_adjacency, "cached": normal}
    observations, trajectories = [], {}
    with torch.inference_mode():
        for name in ("uncached", "cached"):
            model._propagation_adjacency = implementations[name]
            actions = []

            def policy(observation, name=name, actions=actions):
                if name == "uncached":
                    observations.append(torch.from_numpy(observation.copy()))
                action = model(torch.from_numpy(observation)).numpy()
                actions.append(action.copy())
                return action

            env = DrivingEnv(track=Track.shanghai(), max_seconds=600)
            started = time.perf_counter()
            try:
                result = rollout(env, policy, {})
            finally:
                env.close()
            trajectories[name] = {
                "result": result,
                "wall_seconds": time.perf_counter() - started,
                "actions": np.asarray(actions),
            }
        np.testing.assert_array_equal(
            trajectories["uncached"]["actions"], trajectories["cached"]["actions"]
        )
        assert trajectories["uncached"]["result"] == trajectories["cached"]["result"]
        samples = {"uncached": [], "cached": []}
        for name in ("uncached", "cached", "cached", "uncached", "uncached", "cached"):
            model._propagation_adjacency = implementations[name]
            for observation in observations[:20]:
                model(observation)
            started = time.perf_counter()
            for index in range(args.iterations):
                model(observations[index % len(observations)])
            samples[name].append((time.perf_counter() - started) * 1000 / args.iterations)
    write_report(
        args.output,
        {
            "track_id": SHANGHAI_TRACK_ID,
            "graph_id": graph.graph_id,
            "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "environment": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "numpy": np.__version__,
                "platform": platform.platform(),
                "threads": 1,
            },
            "iterations_per_round": args.iterations,
            "milliseconds_per_action": samples,
            "median_milliseconds_per_action": {
                name: statistics.median(values) for name, values in samples.items()
            },
            "full_laps": {
                name: {key: value for key, value in row.items() if key != "actions"}
                for name, row in trajectories.items()
            },
            "actions_bit_identical": True,
            "limitations": (
                "One uncached/cached full-lap pair, fixed initial start, sequential ordering; "
                "microbenchmarks alternate six rounds on the same recorded observations. "
                "No training-throughput or parallel scaling claim. Other local work may compete."
            ),
        },
    )
    print(args.output)


if __name__ == "__main__":
    main()
