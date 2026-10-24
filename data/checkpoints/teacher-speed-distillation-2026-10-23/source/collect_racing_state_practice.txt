"""Label short neural continuations from real high-speed teacher states around the lap."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from flydriver.environment import DrivingEnv
from flydriver.graph import load_graph
from flydriver.learning import (
    DATA_VERSION,
    load_demonstrations,
    load_driving_controller,
    write_report,
)
from flydriver.racing import RacingTeacher
from flydriver.rl_recovery import capture_driving_state, restore_driving_state
from flydriver.sensing import OBSERVATION_SCHEMA
from flydriver.track import SHANGHAI_TRACK_ID, Track
from flydriver.vehicle import ACTION_HZ, PHYSICS_HZ


@torch.inference_mode()
def collect_practice(checkpoint, plan, output, *, seed=20261214, seconds=1.5):
    if output.exists() or output.with_suffix(".json").exists():
        raise ValueError("Preserve previous practice data")
    if not np.isfinite(seconds) or not 0 < seconds <= 5:
        raise ValueError("Use a bounded practice duration in (0, 5] seconds")
    graph, track = load_graph(), Track.shanghai()
    model = load_driving_controller(checkpoint, graph, track)
    teacher = RacingTeacher.load(plan, track)
    rng = np.random.default_rng(seed)
    torch.set_num_threads(1)
    started = perf_counter()
    observations, targets, episodes = [], [], []
    groups, continuations = [], []
    env = DrivingEnv(track=track, max_seconds=600)
    try:
        for group in range(2):
            obs, _ = env.reset(
                options={
                    "lateral_offset": float(rng.uniform(-1.5, 1.5)),
                    "heading_offset": float(rng.uniform(-0.05, 0.05)),
                }
            )
            states, next_mark = [], 0
            while not env.done:
                route = env.tracker.high_water * track.length
                if route >= next_mark:
                    states.append(capture_driving_state(env))
                    next_mark += 100
                obs, _, _, _, info = env.step(teacher.action(env.car))
            if not info["lap_complete"] or not info["lap_valid"]:
                raise ValueError("Teacher source lap must complete before collecting practice")
            group_samples = len(observations)
            for index, state in enumerate(states):
                for lateral, angle in ((0, 0), (-0.1, -0.004), (0.1, 0.004)):
                    env.reset()
                    try:
                        obs = restore_driving_state(env, state, lateral=lateral, angle=angle)
                    except ValueError:
                        continue
                    env.max_ticks = env.ticks + 10 * PHYSICS_HZ
                    count = 0
                    for _ in range(max(1, round(seconds * ACTION_HZ))):
                        observations.append(obs.copy())
                        targets.append(teacher.action(env.car))
                        episodes.append(group)
                        count += 1
                        obs, _, terminated, truncated, info = env.step(
                            model(torch.from_numpy(obs)).numpy()
                        )
                        if terminated or truncated:
                            break
                    continuations.append(
                        {
                            "source_group": group,
                            "source_state_index": index,
                            "source_distance_m": state["tracker"]["high_water"] * track.length,
                            "lateral_perturbation_m": lateral,
                            "heading_perturbation_rad": angle,
                            "samples": count,
                            "termination_reason": info["termination_reason"],
                            "teacher_prefix": True,
                        }
                    )
            groups.append(
                {
                    "source_group": group,
                    "source_teacher_lap_complete": True,
                    "source_states": len(states),
                    "samples": len(observations) - group_samples,
                }
            )
            print({"group": group, "states": len(states), "samples": len(observations)}, flush=True)
    finally:
        env.close()
    metadata = {
        "data_version": DATA_VERSION,
        "track_id": SHANGHAI_TRACK_ID,
        "graph_id": graph.graph_id,
        "observation_schema": OBSERVATION_SCHEMA,
        "method": "teacher_state_initialized_short_neural_continuations",
        "teacher_config": asdict(teacher.config),
        "teacher_plan_sha256": hashlib.sha256(plan.read_bytes()).hexdigest(),
        "rollout_checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "seed": seed,
        "practice_seconds": seconds,
        "spacing_m": 100,
        "source_groups": groups,
        "episodes": groups,
        "continuations": continuations,
        "samples": len(observations),
        "laps": 0,
        "sections": len(continuations),
        "grouping": "All related continuations from one teacher lap share an episode ID",
        "wall_seconds": perf_counter() - started,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        observations=np.asarray(observations, dtype=np.float32),
        actions=np.asarray(targets, dtype=np.float32),
        episodes=np.asarray(episodes, dtype=np.int64),
        metadata=json.dumps(metadata),
    )
    load_demonstrations(output, graph)
    write_report(output.with_suffix(".json"), metadata)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--teacher-plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261214)
    args = parser.parse_args()
    collect_practice(args.checkpoint, args.teacher_plan, args.output, seed=args.seed)


if __name__ == "__main__":
    main()
