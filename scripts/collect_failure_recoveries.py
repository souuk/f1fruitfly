"""Collect teacher labels and successful late recoveries from independent fly starts."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import deque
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
from flydriver.rl_recovery import capture_driving_state, restore_driving_state
from flydriver.sensing import OBSERVATION_SCHEMA
from flydriver.teacher import TeacherConfig, TeacherDriver
from flydriver.track import SHANGHAI_TRACK_ID, Track
from flydriver.vehicle import ACTION_HZ, PHYSICS_HZ


def select_handoffs(states, failure_time, seconds=(3, 6, 9)):
    """Choose distinct valid states at or before each requested pre-failure time."""
    selected = []
    for lag in seconds:
        eligible = [state for state in states if state["ticks"] / PHYSICS_HZ <= failure_time - lag]
        if eligible:
            state = eligible[-1]
            if not any(previous["ticks"] == state["ticks"] for previous in selected):
                selected.append(state)
    return selected


@torch.inference_mode()
def collect(
    checkpoint,
    output,
    *,
    attempts=4,
    max_speed=None,
    seed=20261104,
    teacher_plan=None,
    teacher_config=None,
):
    if output.exists() or output.with_suffix(".json").exists():
        raise ValueError("Choose a new recovery output path")
    if type(attempts) is not int or attempts < 2:
        raise ValueError("Collect at least two independent policy attempts")
    if sum(value is not None for value in (teacher_plan, max_speed, teacher_config)) > 1:
        raise ValueError("Choose one teacher: a cruise target, full configuration or racing plan")
    if teacher_config is not None and not isinstance(teacher_config, TeacherConfig):
        raise ValueError("Recovery teacher configuration must be a validated TeacherConfig")
    graph, track = load_graph(), Track.shanghai()
    parent_digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    actor = load_driving_controller(checkpoint, graph, track)
    plan_digest = hashlib.sha256(teacher_plan.read_bytes()).hexdigest() if teacher_plan else None
    if teacher_plan is None:
        teacher = TeacherDriver(
            track, teacher_config or TeacherConfig(max_speed=15 if max_speed is None else max_speed)
        )
    else:
        from flydriver.racing import RacingTeacher

        teacher = RacingTeacher.load(teacher_plan, track)
    env = DrivingEnv(track=track, max_seconds=600)
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    observations, targets, episodes, outcomes = [], [], [], []
    started = perf_counter()

    def retain(local, metadata):
        episode = len(outcomes)
        observations.extend(row[0] for row in local)
        targets.extend(row[1] for row in local)
        episodes.extend([episode] * len(local))
        outcomes.append({**metadata, "samples": len(local)})

    try:
        for attempt in range(attempts):
            start = {
                "lateral_offset": float(rng.uniform(-1.5, 1.5)),
                "heading_offset": float(rng.uniform(-0.05, 0.05)),
            }
            env.max_ticks = 600 * PHYSICS_HZ
            observation, _ = env.reset(options=start)
            recent = deque(maxlen=24)
            prefix = []
            steps = 0
            while not env.done:
                if steps % (ACTION_HZ // 2) == 0:
                    recent.append(capture_driving_state(env))
                if steps % 2 == 0:
                    prefix.append(
                        (observation.copy(), teacher.action(env.car), env.simulation_time)
                    )
                observation, _, _, _, _ = env.step(actor(torch.from_numpy(observation)).numpy())
                steps += 1
            failure_time = env.simulation_time
            parent_distance = env.tracker.high_water * track.length
            complete = env.tracker.complete
            # Exclude the final three seconds; late teacher actions may already be unrecoverable.
            safe_prefix = (
                prefix if complete else [row for row in prefix if row[2] <= failure_time - 3]
            )
            retain(
                safe_prefix,
                {
                    "kind": "teacher_labels_on_neural_states",
                    "attempt": attempt,
                    "start": start,
                    "parent_distance_m": parent_distance,
                    "neural_lap_complete": complete,
                },
            )
            if complete:
                continue
            for state in select_handoffs(list(recent), failure_time):
                for lateral, angle in ((0, 0), (-0.25, -0.01), (0.25, 0.01)):
                    try:
                        observation = restore_driving_state(
                            env, state, lateral=lateral, angle=angle
                        )
                    except ValueError:
                        continue  # Physical perturbation outside the road is never training data.
                    env.max_ticks = env.ticks + 180 * PHYSICS_HZ
                    target_distance = min(parent_distance + 250, track.length)
                    local = []
                    steps = 0
                    while not env.done and env.tracker.high_water * track.length < target_distance:
                        action = teacher.action(env.car)
                        if steps % 2 == 0:
                            local.append((observation.copy(), action.copy()))
                        observation, _, _, _, _ = env.step(action)
                        steps += 1
                    final_distance = env.tracker.high_water * track.length
                    accepted = env.tracker.complete or (
                        not env.done and final_distance >= target_distance
                    )
                    metadata = {
                        "kind": "offline_teacher_recovery",
                        "attempt": attempt,
                        "handoff_seconds_before_failure": failure_time
                        - state["ticks"] / PHYSICS_HZ,
                        "lateral_perturbation_m": lateral,
                        "heading_perturbation_rad": angle,
                        "parent_distance_m": parent_distance,
                        "final_distance_m": final_distance,
                        "recovery_target_distance_m": target_distance,
                        "complete_after_handoff": env.tracker.complete,
                        "accepted": accepted,
                        "assisted_prefix": True,
                        "termination_reason": env.tracker.reason,
                    }
                    retain(local if accepted else [], metadata)
            print(
                f"Collected attempt {attempt + 1}/{attempts}: {len(observations)} samples",
                flush=True,
            )
    finally:
        env.close()
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != parent_digest:
        raise ValueError("Source checkpoint changed during recovery collection")
    if teacher_plan and hashlib.sha256(teacher_plan.read_bytes()).hexdigest() != plan_digest:
        raise ValueError("Teacher plan changed during recovery collection")
    if len(set(episodes)) < 2:
        raise ValueError("Recovery collection did not yield two usable independent episodes")
    metadata = {
        "data_version": DATA_VERSION,
        "track_id": SHANGHAI_TRACK_ID,
        "graph_id": graph.graph_id,
        "observation_schema": OBSERVATION_SCHEMA,
        "seed": seed,
        "method": "independent_policy_prefixes_and_filtered_teacher_recoveries",
        "checkpoint_sha256": parent_digest,
        "teacher_config": asdict(teacher.config),
        "teacher_plan_sha256": plan_digest,
        "attempts": attempts,
        "samples": len(observations),
        "episodes": outcomes,
        "sample_hz": ACTION_HZ / 2,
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--attempts", type=int, default=4)
    teacher_source = parser.add_mutually_exclusive_group()
    teacher_source.add_argument(
        "--max-speed", type=float, help="Teacher target in m/s (default 15)"
    )
    teacher_source.add_argument("--teacher-plan", type=Path, help="Matching racing-teacher plan")
    teacher_source.add_argument(
        "--teacher-config",
        type=Path,
        help="JSON file with the full centerline teacher configuration",
    )
    parser.add_argument("--seed", type=int, default=20261104)
    args = parser.parse_args()
    result = collect(
        args.checkpoint,
        args.output,
        attempts=args.attempts,
        max_speed=args.max_speed,
        seed=args.seed,
        teacher_plan=args.teacher_plan,
        teacher_config=TeacherConfig(**json.loads(args.teacher_config.read_text(encoding="utf-8")))
        if args.teacher_config is not None
        else None,
    )
    print({"samples": result["samples"], "wall_seconds": result["wall_seconds"]})
