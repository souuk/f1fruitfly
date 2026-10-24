"""Reproducible teacher demonstrations, sensor-only imitation, and independent evaluation."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from flydriver.controller import FlyController
from flydriver.environment import DrivingEnv
from flydriver.graph import FlyGraph
from flydriver.sensing import OBSERVATION_SCHEMA, OBSERVATION_SIZE, RAY_ANGLES
from flydriver.storage import atomic_replace
from flydriver.teacher import TeacherConfig, TeacherDriver
from flydriver.track import SHANGHAI_TRACK_ID, Track, require_shanghai
from flydriver.vehicle import ACTION_HZ

DATA_VERSION = 1

if TYPE_CHECKING:
    from flydriver.best_policy import BestPolicyStore


def track_id(track: Track) -> str:
    return hashlib.sha256(track.identity_bytes()).hexdigest()


def driving_score(result: dict) -> tuple[float, float]:
    completion = result["completion_rate"]
    distance = result["mean_route_distance_reached_m"]
    lap_time = result["median_valid_lap_time_seconds"]
    if not np.isfinite([completion, distance]).all() or not (
        0 <= completion <= 1 and 0 <= distance <= 5451.001
    ):
        raise ValueError("Driving scores require finite completion and Shanghai distance metrics")
    if completion:
        if lap_time is None or not np.isfinite(lap_time) or lap_time <= 0:
            raise ValueError("Completed laps require a finite positive median time")
    elif lap_time is not None:
        raise ValueError("Failed driving attempts cannot have a valid lap time")
    return completion, -lap_time if completion else distance


def write_report(path: Path, result: dict) -> None:
    def validate(value, inherited_track=None):
        if isinstance(value, dict):
            identity = value.get("track_id", inherited_track)
            if identity is not None and identity != SHANGHAI_TRACK_ID:
                raise ValueError("Reports require the updated Shanghai track identity")
            if (
                value.keys()
                & {
                    "lap_time",
                    "lap_time_seconds",
                    "best_lap_time_seconds",
                    "best_valid_lap_time_seconds",
                    "median_valid_lap_time_seconds",
                    "valid_lap_times_seconds",
                    "completion_rate",
                    "mean_speed_kmh",
                    "peak_speed_kmh",
                    "mean_route_distance_reached_m",
                    "route_distance_reached_m",
                }
                and identity != SHANGHAI_TRACK_ID
            ):
                raise ValueError("Driving metrics require the updated Shanghai track identity")
            for child in value.values():
                validate(child, identity)
        elif isinstance(value, list):
            for child in value:
                validate(child, inherited_track)

    validate(result)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )


def full_lap_starts(count: int = 10) -> list[dict]:
    """Fixed evaluation starts, independent of demonstration RNG and training seed."""
    if count < 1:
        raise ValueError("Start count must be positive")
    rng = np.random.default_rng(20261022)
    starts = [{}]
    starts.extend(
        {
            "lateral_offset": float(rng.uniform(-1.5, 1.5)),
            "heading_offset": float(rng.uniform(-0.05, 0.05)),
        }
        for _ in range(count - 1)
    )
    return starts


def section_starts() -> list[dict]:
    # Enter the tight hairpin from gate 19: a centerline reset at gate 20 itself
    # fails even for the teacher, at either 7 or 14 m/s, without its approach state.
    return [{"start_gate": gate, "speed": 7.0} for gate in (0, 4, 8, 12, 16, 19, 24, 28)]


def load_driving_controller(path: Path, graph: FlyGraph, track: Track) -> FlyController:
    require_shanghai(track)
    model = FlyController.load(path, graph).eval()
    if model.training_metadata.get("track_id") != track_id(track):
        raise ValueError(
            "Driving checkpoint requires matching updated Shanghai training track metadata"
        )
    return model


def load_policy_and_track(path: Path, graph: FlyGraph, track: Track | None = None):
    """Load a policy for the updated Shanghai circuit; never infer a different road."""
    track = require_shanghai(track)
    return load_driving_controller(path, graph, track), track


def rollout(
    env: DrivingEnv, policy, start: dict, *, seconds: float | None = None, stop_requested=None
) -> dict:
    require_shanghai(env.track)
    observation, info = env.reset(options=start)
    distance = 0.0
    speed_integral = 0.0
    peak_speed = env.car.speed
    cruise_seconds = 0.0
    overspeed_seconds = 0.0
    steps = 0
    while not env.done and (seconds is None or steps < round(seconds * ACTION_HZ)):
        if stop_requested is not None and stop_requested():
            raise InterruptedError("Driving evaluation cancelled; no partial score is valid")
        old_position = env.car.position
        old_speed, old_time = env.car.speed, env.simulation_time
        observation, _, _, _, info = env.step(policy(observation))
        elapsed = env.simulation_time - old_time
        speed_integral += (old_speed + env.car.speed) * 0.5 * elapsed
        peak_speed = max(peak_speed, env.car.speed)
        cruise_seconds += elapsed if 245 <= env.car.speed * 3.6 <= 255 else 0
        overspeed_seconds += elapsed if env.car.speed * 3.6 > 255 else 0
        distance += float(np.linalg.norm(env.car.position - old_position))
        steps += 1
    complete = bool(info["lap_complete"] and info["lap_valid"])
    return {
        "track_id": track_id(env.track),
        "start": start,
        "lap_complete": complete,
        "lap_time_seconds": info["lap_time"] if complete else None,
        "progress": info["progress"],
        "route_distance_reached_m": env.tracker.high_water * env.track.length,
        "travel_distance_m": distance,
        "mean_speed_kmh": speed_integral / env.simulation_time * 3.6
        if env.simulation_time
        else 0.0,
        "peak_speed_kmh": peak_speed * 3.6,
        "seconds_within_245_to_255_kmh": cruise_seconds,
        "seconds_above_255_kmh": overspeed_seconds,
        "simulation_seconds": info["simulation_time"],
        "termination_reason": info["termination_reason"]
        or ("lap_complete" if complete else "section_end"),
        "section_survived": bool(not env.done or complete),
        "section_passed": bool(
            (not env.done or complete) and env.tracker.high_water * env.track.length >= 75
        ),
        "action_steps": steps,
    }


def evaluate(
    graph: FlyGraph,
    checkpoint: Path | None,
    *,
    teacher: bool = False,
    runs: int = 10,
    sections: bool = False,
    max_seconds: float = 600,
    teacher_config: TeacherConfig | None = None,
    teacher_plan: Path | None = None,
    track: Track | None = None,
    stop_requested=None,
    workers: int = 1,
) -> dict:
    if type(workers) is not int or workers < 1:
        raise ValueError("Evaluation workers must be positive integers")
    if teacher and workers != 1:
        raise ValueError("Parallel evaluation currently supports learned controllers only")
    if teacher_plan is not None and (not teacher or teacher_config is not None):
        raise ValueError("A racing teacher plan requires --teacher and no cruise-speed override")
    track = require_shanghai(track)
    torch.set_num_threads(1)
    if not teacher:
        if teacher_config is not None:
            raise ValueError("Teacher speed configuration cannot be applied to learned evaluation")
        if checkpoint is None:
            raise ValueError("Evaluation requires a checkpoint or --teacher")
        model, track = load_policy_and_track(checkpoint, graph, track)
    env = DrivingEnv(track=track, max_seconds=max_seconds)
    if teacher:
        if teacher_plan is None:
            driver = TeacherDriver(env.track, teacher_config)
        else:
            from flydriver.racing import RacingTeacher

            driver = RacingTeacher.load(teacher_plan, env.track)

        def policy(observation):
            return driver.action(env.car)
    else:

        @torch.inference_mode()
        def policy(observation):
            return model(torch.from_numpy(observation)).numpy()

    started = time.perf_counter()
    starts = section_starts() if sections else full_lap_starts(runs)
    try:
        if workers > 1:
            from flydriver.evaluation_workers import parallel_rollouts

            measured = parallel_rollouts(
                graph,
                checkpoint,
                starts,
                workers=workers,
                max_seconds=max_seconds,
                seconds=15 if sections else None,
                stop_requested=stop_requested,
            )
        else:
            measured = (
                rollout(
                    env,
                    policy,
                    start,
                    seconds=15 if sections else None,
                    stop_requested=stop_requested,
                )
                for start in starts
            )
        results = []
        for index, result in enumerate(measured):
            results.append(result)
            print(
                f"Evaluated run {index + 1}/{len(starts)}: "
                f"{result['route_distance_reached_m']:.1f} m, {result['termination_reason']}",
                file=sys.stderr,
                flush=True,
            )
    finally:
        env.close()
    lap_times = [run["lap_time_seconds"] for run in results if run["lap_complete"]]
    return {
        "driver": "teacher" if teacher else "learned_sensor_only",
        "teacher_config": asdict(driver.config) if teacher else None,
        "teacher_plan_sha256": hashlib.sha256(teacher_plan.read_bytes()).hexdigest()
        if teacher_plan is not None
        else None,
        "graph_id": graph.graph_id,
        "track_id": track_id(env.track),
        "observation_schema": OBSERVATION_SCHEMA,
        "inference_workers": workers,
        "checkpoint_sha256": None
        if teacher
        else hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "task": "15_second_sections" if sections else "full_laps",
        "max_seconds": max_seconds,
        "runs": results,
        "completion_rate": len(lap_times) / len(results),
        "section_survival_rate": sum(run["section_survived"] for run in results) / len(results),
        "section_pass_rate": sum(run["section_passed"] for run in results) / len(results)
        if sections
        else None,
        "mean_route_distance_reached_m": float(
            np.mean([run["route_distance_reached_m"] for run in results])
        ),
        "mean_speed_kmh": float(np.mean([run["mean_speed_kmh"] for run in results])),
        "peak_speed_kmh": max(run["peak_speed_kmh"] for run in results),
        "cruise_time_fraction": sum(run["seconds_within_245_to_255_kmh"] for run in results)
        / sum(run["simulation_seconds"] for run in results),
        "valid_lap_times_seconds": lap_times,
        "best_valid_lap_time_seconds": min(lap_times) if lap_times else None,
        "median_valid_lap_time_seconds": float(np.median(lap_times)) if lap_times else None,
        "wall_seconds": time.perf_counter() - started,
    }


def collect_demonstrations(
    output: Path,
    graph: FlyGraph,
    *,
    seed: int = 7,
    laps: int = 3,
    sections: int = 64,
    teacher_config: TeacherConfig | None = None,
    rollout_checkpoint: Path | None = None,
    policy_probability: float = 0.0,
    standing_starts: bool = False,
    policy_laps: int = 0,
    policy_lap_seconds: float = 200,
    teacher_plan: Path | None = None,
    track: Track | None = None,
) -> dict:
    if teacher_plan is not None and teacher_config is not None:
        raise ValueError("Choose a racing teacher plan or a cruise teacher configuration")
    if laps < 1 or sections < 0 or policy_laps < 0:
        raise ValueError("Collect at least one lap and a nonnegative number of sections")
    if not np.isfinite(policy_lap_seconds) or not 0 < policy_lap_seconds <= 600:
        raise ValueError("Policy lap collection duration must be finite and in (0, 600]")
    policy_steps = max(1, round(policy_lap_seconds * ACTION_HZ))
    if not np.isfinite(policy_probability) or not 0 <= policy_probability <= 1:
        raise ValueError("Policy probability must be finite and in [0, 1]")
    if policy_probability and rollout_checkpoint is None:
        raise ValueError("Mixed demonstrations require a rollout checkpoint")
    if policy_laps and rollout_checkpoint is None:
        raise ValueError("Policy laps require a rollout checkpoint")
    track = require_shanghai(track)
    rng = np.random.default_rng(seed)
    env = DrivingEnv(track=track)
    if teacher_plan is None:
        teacher = TeacherDriver(env.track, teacher_config)
    else:
        from flydriver.racing import RacingTeacher

        teacher = RacingTeacher.load(teacher_plan, env.track)
    torch.set_num_threads(1)
    rollout_model = (
        load_driving_controller(rollout_checkpoint, graph, env.track)
        if rollout_checkpoint is not None
        else None
    )
    observations, actions, episodes, results = [], [], [], []
    starts = [
        {
            "lateral_offset": float(rng.uniform(-1.5, 1.5)),
            "heading_offset": float(rng.uniform(-0.05, 0.05)),
        }
        for _ in range(laps)
    ]
    starts.extend(
        {
            "start_gate": index % 32,
            "lateral_offset": float(rng.uniform(-4, 4)),
            "heading_offset": float(rng.uniform(-0.15, 0.15)),
            "speed": float(rng.uniform(7, 24)),
        }
        for index in range(sections)
    )
    if teacher_plan is not None or teacher.config.max_speed > 24:
        for index, start in enumerate(starts[laps:]):
            route = start["start_gate"] * env.track.length / 32 - 8
            start["speed"] = float(rng.uniform(0.5, 0.95) * teacher.target_speed(route, 0))
            if standing_starts and (index + index // 32) % 2 == 0:
                start["speed"] = 0.0
    starts.extend(
        {
            "lateral_offset": float(rng.uniform(-1.5, 1.5)),
            "heading_offset": float(rng.uniform(-0.05, 0.05)),
        }
        for _ in range(policy_laps)
    )
    if env.track.variable_widths:
        for start in starts:
            route = start.get("start_gate", 0) * env.track.length / 32 - 8
            bound = min(env.track.width / 4, float(env.track.width_at(route).min()) - 2.2)
            start["lateral_offset"] = float(np.clip(start["lateral_offset"], -bound, bound))
    started = time.perf_counter()
    try:
        for episode, start in enumerate(starts):
            obs, info = env.reset(options=start)
            policy_lap = episode >= laps + sections
            limit = 18_000 if episode < laps else policy_steps if policy_lap else 15 * ACTION_HZ
            for _ in range(limit):
                action = teacher.action(env.car)
                observations.append(obs)
                actions.append(action)
                episodes.append(episode)
                executed = action
                if (
                    episode >= laps
                    and rollout_model is not None
                    and (policy_lap or rng.random() < policy_probability)
                ):
                    with torch.inference_mode():
                        executed = rollout_model(torch.from_numpy(obs)).numpy()
                obs, _, terminated, truncated, info = env.step(executed)
                if terminated or truncated:
                    break
            results.append(
                {
                    "start": start,
                    "complete_lap": info["lap_complete"],
                    "valid": info["lap_valid"],
                    "reason": info["termination_reason"],
                    "lap_time_seconds": info["lap_time"],
                }
            )
            print(
                f"Collected episode {episode + 1}/{len(starts)}: {len(observations)} samples",
                file=sys.stderr,
                flush=True,
            )
    finally:
        env.close()
    if not all(result["complete_lap"] for result in results[:laps]):
        raise RuntimeError("Teacher failed a required demonstration lap")
    metadata = {
        "data_version": DATA_VERSION,
        "graph_id": graph.graph_id,
        "track_id": track_id(env.track),
        "observation_schema": OBSERVATION_SCHEMA,
        "seed": seed,
        "teacher_config": asdict(teacher.config),
        "teacher_plan_sha256": hashlib.sha256(teacher_plan.read_bytes()).hexdigest()
        if teacher_plan is not None
        else None,
        "rollout_checkpoint_sha256": hashlib.sha256(rollout_checkpoint.read_bytes()).hexdigest()
        if rollout_checkpoint is not None
        else None,
        "policy_probability_on_sections": policy_probability,
        "standing_starts": standing_starts,
        "policy_laps": policy_laps,
        "policy_lap_seconds": policy_lap_seconds,
        "laps": laps,
        "sections": sections,
        "samples": len(observations),
        "episodes": results,
        "wall_seconds": time.perf_counter() - started,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as stream:
        np.savez_compressed(
            stream,
            observations=np.asarray(observations, dtype=np.float32),
            actions=np.asarray(actions, dtype=np.float32),
            episodes=np.asarray(episodes, dtype=np.int64),
            metadata=json.dumps(metadata),
        )
    return metadata


def load_demonstrations(path: Path, graph: FlyGraph, track: Track | None = None):
    track = require_shanghai(track)
    try:
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"].item()))
            observations, actions, episodes = (
                data[key].copy() for key in ("observations", "actions", "episodes")
            )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "Demonstrations require numeric arrays and scalar JSON metadata"
        ) from error
    if not isinstance(metadata, dict):
        raise ValueError("Demonstration metadata must be a dictionary")
    expected = {
        "data_version": DATA_VERSION,
        "graph_id": graph.graph_id,
        "track_id": track_id(track),
        "observation_schema": OBSERVATION_SCHEMA,
    }
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError("Demonstrations have incompatible graph, track, or sensor metadata")
    n = observations.shape[0] if observations.ndim else 0
    if (
        n < 2
        or observations.shape != (n, OBSERVATION_SIZE)
        or actions.shape != (n, 2)
        or episodes.shape != (n,)
        or observations.dtype.kind != "f"
        or actions.dtype.kind != "f"
    ):
        raise ValueError("Invalid demonstration array shapes")
    if (
        not np.isfinite(observations).all()
        or not np.isfinite(actions).all()
        or (abs(actions) > 1).any()
        or (abs(observations) > 1).any()
        or (observations[:, :18] < 0).any()
    ):
        raise ValueError("Demonstration values must be finite and within sensor/action bounds")
    if episodes.dtype.kind not in "iu" or (episodes < 0).any() or len(np.unique(episodes)) < 2:
        raise ValueError("Demonstrations need at least two independent episodes for validation")
    return observations.astype(np.float32), actions.astype(np.float32), episodes, metadata


def mirror_driving_samples(observations: np.ndarray, actions: np.ndarray):
    """Physical left/right reflection, using only the existing sensor/action contract."""
    mirrored_observations, mirrored_actions = observations.copy(), actions.copy()
    count = len(RAY_ANGLES)
    mirrored_observations[:, :count] = observations[:, :count][:, ::-1]
    mirrored_observations[:, count + 1 :] *= -1
    mirrored_actions[:, 0] *= -1
    return mirrored_observations, mirrored_actions


def train_imitation(
    data: Path,
    output: Path,
    graph: FlyGraph,
    *,
    seed: int = 7,
    epochs: int = 200,
    batch_size: int = 512,
    learning_rate: float = 0.003,
    initial_checkpoint: Path | None = None,
    steering_weight: float = 16.0,
    learn_edge_gains: bool = False,
    readout_hidden: int = 0,
    track: Track | None = None,
    driving_selection: bool = False,
    evaluation_interval: int = 50,
    mirror_augmentation: bool = False,
    best_policy_store: BestPolicyStore | None = None,
    threads: int = 1,
    teacher_mix: float = 1.0,
    evaluation_archive: Path | None = None,
    evaluation_workers: int = 1,
    loss_space: str = "actions",
) -> dict:
    if epochs < 1 or batch_size < 1 or not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Training epochs, batch size, and learning rate must be positive")
    if not np.isfinite(steering_weight) or steering_weight <= 0:
        raise ValueError("Steering loss weight must be finite and positive")
    if not np.isfinite(teacher_mix) or not 0 <= teacher_mix <= 1:
        raise ValueError("Teacher mix must be finite and in [0, 1]")
    if teacher_mix < 1 and initial_checkpoint is None:
        raise ValueError("Gentle teacher mixing requires saved initial checkpoint weights")
    if loss_space not in ("actions", "logits"):
        raise ValueError("Training loss space must be actions or logits")
    if type(evaluation_interval) is not int or evaluation_interval < 1:
        raise ValueError("Driving evaluation interval must be a positive integer")
    from flydriver.resources import training_thread_count

    threads = training_thread_count(threads=threads)
    if type(evaluation_workers) is not int or not 1 <= evaluation_workers <= threads:
        raise ValueError("Evaluation workers must fit the requested training CPU pool")
    if output.resolve() == data.resolve() or output.suffix.lower() == ".json":
        raise ValueError("Checkpoint output must differ from the input data and JSON report")
    if best_policy_store is not None and (
        output.resolve() == best_policy_store.bundled_checkpoint.resolve()
        or output.with_suffix(".json").resolve() == best_policy_store.path.resolve()
        or output.resolve().is_relative_to(best_policy_store.path.with_suffix("").resolve())
    ):
        raise ValueError("Training output must not overwrite the best-fly record or its snapshots")
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    track = require_shanghai(track)
    epoch_offset = best_policy_store.state["epochs_trained"] if best_policy_store else 0
    initial_is_best = (
        best_policy_store is not None
        and initial_checkpoint is not None
        and hashlib.sha256(initial_checkpoint.read_bytes()).hexdigest()
        == best_policy_store.state["checkpoint_sha256"]
    )
    obs, targets, episode_ids, metadata = load_demonstrations(data, graph, track)
    ids = rng.permutation(np.unique(episode_ids))
    validation_ids = ids[: max(1, len(ids) // 5)]
    validation = np.isin(episode_ids, validation_ids)
    original_train_samples = int((~validation).sum())
    if mirror_augmentation:
        reflected_obs, reflected_targets = mirror_driving_samples(
            obs[~validation], targets[~validation]
        )
        obs = np.concatenate((obs, reflected_obs))
        targets = np.concatenate((targets, reflected_targets))
        validation = np.concatenate((validation, np.zeros(original_train_samples, dtype=bool)))
    train_indices = np.flatnonzero(~validation)
    mean = obs[~validation].mean(axis=0)
    scale = np.maximum(obs[~validation].std(axis=0), 0.02)
    x, y = torch.from_numpy((obs - mean) / scale), torch.from_numpy(targets)
    model = (
        load_driving_controller(initial_checkpoint, graph, track)
        if initial_checkpoint is not None
        else FlyController(graph)
    )
    # Capture the incumbent's outputs once, before changing normalization or training.
    # Validation still measures error against the unblended expert actions.
    training_targets = y
    if teacher_mix < 1:
        training_targets = y.clone()
        with torch.inference_mode():
            for begin in range(0, len(train_indices), batch_size):
                indices = train_indices[begin : begin + batch_size]
                incumbent_actions = model(torch.from_numpy(obs[indices]))
                training_targets[indices] = incumbent_actions + teacher_mix * (
                    y[indices] - incumbent_actions
                )
    initial_track_id = model.training_metadata.get("track_id")
    if (learn_edge_gains and model.edge_log_gain is None) or (
        readout_hidden and readout_hidden != model.readout_hidden
    ):
        expanded = FlyController(
            graph,
            learn_edge_gains=learn_edge_gains or model.edge_log_gain is not None,
            readout_hidden=readout_hidden or model.readout_hidden,
        )
        target_state = expanded.state_dict()
        compatible = {
            key: value
            for key, value in model.state_dict().items()
            if key in target_state and value.shape == target_state[key].shape
        }
        expanded.load_state_dict(compatible, strict=False)
        if model.readout_hidden and expanded.readout_hidden > model.readout_hidden:
            # Add readout capacity without destroying the current policy. New
            # hidden units start with zero contribution to the action logits.
            with torch.no_grad():
                count = model.readout_hidden
                expanded.readout[0].weight[:count].copy_(model.readout[0].weight)
                expanded.readout[0].bias[:count].copy_(model.readout[0].bias)
                expanded.readout[2].weight.zero_()
                expanded.readout[2].weight[:, :count].copy_(model.readout[2].weight)
                expanded.readout[2].bias.copy_(model.readout[2].bias)
        model = expanded
    if initial_checkpoint is not None:
        # Convert the runtime encoder to the new dataset's standardized coordinates.
        with torch.no_grad():
            model.encoder.bias.add_(model.encoder.weight @ torch.from_numpy(mean))
            model.encoder.weight.mul_(torch.from_numpy(scale))
    model.training_metadata = {
        "method": "behavior_cloning",
        "track_id": metadata["track_id"],
        "data_sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "steering_loss_weight": steering_weight,
        "connectivity_mode": model.connectivity_mode,
        "readout_hidden": model.readout_hidden,
        "input_mean": mean.tolist(),
        "input_scale": scale.tolist(),
        "normalization_folded_into_encoder": True,
        "initial_checkpoint_sha256": hashlib.sha256(initial_checkpoint.read_bytes()).hexdigest()
        if initial_checkpoint is not None
        else None,
        "teacher_config": metadata.get("teacher_config"),
        "teacher_plan_sha256": metadata.get("teacher_plan_sha256"),
        "initial_track_id": initial_track_id,
        "selection_method": "development_laps" if driving_selection else "held_out_episode_loss",
        "mirror_augmentation": mirror_augmentation,
        "threads": threads,
        "evaluation_workers": evaluation_workers,
        "teacher_mix": teacher_mix,
        "training_target": "teacher_actions" if teacher_mix == 1 else "frozen_initial_policy_blend",
        "training_loss_space": loss_space,
        "training_target_clip": 0.999 if loss_space == "logits" else None,
    }
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=learning_rate / 10
    )
    action_weights = torch.tensor([steering_weight, 1.0])
    best_loss, best_epoch, history = float("inf"), 0, []
    selected_epoch, selected_loss = 0, float("inf")
    best_driving_score = (-1.0, 0.0)
    selection_history = []

    def save_runtime_policy(path, epoch):
        model.training_metadata["selected_epoch"] = epoch
        if best_policy_store is not None:
            model.training_metadata["selected_global_epoch"] = epoch_offset + epoch
            model.training_metadata["global_epoch_offset"] = epoch_offset
        saved = deepcopy(model)
        with torch.no_grad():
            saved.encoder.weight.div_(torch.from_numpy(scale))
            saved.encoder.bias.sub_(saved.encoder.weight @ torch.from_numpy(mean))
        saved.save(path)

    started = time.perf_counter()
    print(
        f"Headless fly training: {len(train_indices):,} training samples, "
        f"{int(validation.sum()):,} validation samples, {epochs} epochs. "
        f"{threads} CPU training threads. Saving selected checkpoint to {output}",
        file=sys.stderr,
        flush=True,
    )
    with torch.no_grad():
        initial_errors = (model(x[validation]) - y[validation]).square().mean(dim=0)
        initial_loss = float(initial_errors.mean())
        initial_weighted_loss = float((initial_errors * action_weights).mean())
    if driving_selection and initial_is_best:
        best_driving_score = driving_score(best_policy_store.state["evaluation"])
        selected_loss = initial_weighted_loss
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(output.name + ".tmp")
        temporary.write_bytes(initial_checkpoint.read_bytes())
        atomic_replace(temporary, output)
    for epoch in range(1, epochs + 1):
        model.train()
        permutation = rng.permutation(train_indices)
        total = 0.0
        for begin in range(0, len(permutation), batch_size):
            indices = permutation[begin : begin + batch_size]
            if loss_space == "logits":
                activity, _ = model._propagate(x[indices])
                prediction = model.readout(activity)
                expected = training_targets[indices].clamp(-0.999, 0.999).atanh()
            else:
                prediction = model(x[indices])
                expected = training_targets[indices]
            # Steering gets equal influence despite its smaller typical magnitude.
            loss = ((prediction - expected).square() * action_weights).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            if model.edge_log_gain is not None:
                with torch.no_grad():
                    model.edge_log_gain.clamp_(-2, 2)
            total += float(loss.detach()) * len(indices)
        model.eval()
        with torch.no_grad():
            errors = (model(x[validation]) - y[validation]).square().mean(dim=0)
            validation_loss = float((errors * action_weights).mean())
        if best_policy_store is not None:
            best_policy_store.record_epoch(epoch_offset + epoch)
        if validation_loss < best_loss:
            best_loss, best_epoch = validation_loss, epoch
            if not driving_selection:
                selected_epoch, selected_loss = epoch, validation_loss
                save_runtime_policy(output, epoch)
        if (driving_selection or best_policy_store is not None) and (
            epoch == 1 or epoch % evaluation_interval == 0 or epoch == epochs
        ):
            candidate_path = output.with_name(output.name + ".evaluation.pt")
            save_runtime_policy(candidate_path, epoch)
            try:
                driving = evaluate(
                    graph,
                    candidate_path,
                    runs=10 if best_policy_store is not None else 3,
                    max_seconds=600 if best_policy_store is not None else 200,
                    track=track,
                    **({"workers": evaluation_workers} if evaluation_workers > 1 else {}),
                )
            finally:
                # Driving inference is intentionally single-threaded; restore the
                # training pool even if evaluation fails or the run is interrupted.
                torch.set_num_threads(threads)
            score = driving_score(driving)
            selection_history.append(
                {
                    "epoch": epoch,
                    "score": list(score),
                    "validation_weighted_mse": validation_loss,
                    "evaluation": driving,
                }
            )
            if evaluation_archive is not None:
                evaluation_archive.mkdir(parents=True, exist_ok=True)
                archived = (
                    evaluation_archive
                    / f"epoch-{epoch_offset + epoch:08d}-{driving['checkpoint_sha256'][:12]}.pt"
                )
                raw = candidate_path.read_bytes()
                if hashlib.sha256(raw).hexdigest() != driving["checkpoint_sha256"]:
                    raise ValueError("Evaluated candidate changed before archival")
                if archived.exists() and archived.read_bytes() != raw:
                    raise ValueError("Candidate archive already contains different weights")
                if not archived.exists():
                    temporary = archived.with_suffix(".pt.tmp")
                    temporary.write_bytes(raw)
                    atomic_replace(temporary, archived)
                selection_history[-1]["checkpoint_path"] = str(archived)
            if driving_selection and score > best_driving_score:
                best_driving_score = score
                selected_epoch, selected_loss = epoch, validation_loss
                save_runtime_policy(output, epoch)
            if best_policy_store is not None:
                promoted = best_policy_store.consider(candidate_path, driving, epoch_offset + epoch)
                selection_history[-1]["global_epoch"] = epoch_offset + epoch
                selection_history[-1]["promoted_to_best"] = promoted
                if promoted:
                    print(
                        f"Saved new best fly at global epoch {epoch_offset + epoch}: score={score}",
                        file=sys.stderr,
                        flush=True,
                    )
            candidate_path.unlink(missing_ok=True)
            print(
                f"Driving selection epoch {epoch}: score={score}, selected={selected_epoch}",
                file=sys.stderr,
                flush=True,
            )
        scheduler.step()
        print(
            f"Epoch {epoch}/{epochs}: train loss {total / len(train_indices):.6f}, "
            f"validation loss {validation_loss:.6f}, selected epoch {selected_epoch}, "
            f"elapsed {time.perf_counter() - started:.1f}s",
            file=sys.stderr,
            flush=True,
        )
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            history.append(
                {
                    "epoch": epoch,
                    "train_weighted_mse": total / len(train_indices),
                    "validation_weighted_mse": validation_loss,
                    "validation_action_mse": errors.tolist(),
                }
            )
    result = {
        "method": "sensor_only_behavior_cloning",
        "connectivity_mode": model.connectivity_mode,
        "readout_hidden": model.readout_hidden,
        "graph_id": graph.graph_id,
        "track_id": metadata["track_id"],
        "observation_schema": OBSERVATION_SCHEMA,
        "data_sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
        "checkpoint_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "threads": threads,
        "evaluation_workers": evaluation_workers,
        "teacher_mix": teacher_mix,
        "training_target": "teacher_actions" if teacher_mix == 1 else "frozen_initial_policy_blend",
        "training_loss_space": loss_space,
        "training_target_clip": 0.999 if loss_space == "logits" else None,
        "initial_checkpoint_sha256": model.training_metadata["initial_checkpoint_sha256"],
        "initial_track_id": initial_track_id,
        "teacher_config": metadata.get("teacher_config"),
        "teacher_plan_sha256": metadata.get("teacher_plan_sha256"),
        "action_loss_weights": action_weights.tolist(),
        "input_normalization": "training_episode_statistics_folded_into_encoder",
        "scheduler": "cosine_to_one_tenth_learning_rate",
        "train_samples": len(train_indices),
        "original_train_samples": original_train_samples,
        "mirror_augmentation": mirror_augmentation,
        "validation_samples": int(validation.sum()),
        "validation_episode_ids": validation_ids.tolist(),
        "initial_validation_mse": initial_loss,
        "initial_validation_weighted_mse": initial_weighted_loss,
        "best_validation_weighted_mse": best_loss,
        "best_epoch": best_epoch,
        "selected_epoch": selected_epoch,
        "selected_validation_weighted_mse": selected_loss,
        "selection_method": "development_laps" if driving_selection else "held_out_episode_loss",
        "driving_selection_history": selection_history,
        "history": history,
        "wall_seconds": time.perf_counter() - started,
    }
    if best_policy_store is not None:
        result.update(
            global_epoch_offset=epoch_offset,
            global_epochs_trained=epoch_offset + epochs,
            selected_global_epoch=epoch_offset + selected_epoch
            if selected_epoch
            else best_policy_store.state["selected_global_epoch"],
            best_saved_global_epoch=best_policy_store.state["selected_global_epoch"],
            best_saved_checkpoint=str(best_policy_store.checkpoint),
            driving_evaluation_runs=10,
            driving_evaluation_max_seconds=600,
        )
    write_report(output.with_suffix(".json"), result)
    return result
