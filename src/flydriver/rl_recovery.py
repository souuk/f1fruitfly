"""Portable real-speed starting states taken from an unassisted saved fly attempt."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import asdict

import numpy as np
import torch

from flydriver.environment import DrivingEnv
from flydriver.graph import load_graph
from flydriver.laps import LapTracker
from flydriver.track import SHANGHAI_TRACK_ID, Track
from flydriver.vehicle import Car


def capture_driving_state(env):
    return {
        "car": asdict(env.car),
        "ticks": env.ticks,
        "tracker": {
            key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in vars(env.tracker).items()
            if key != "track"
        },
    }


def restore_driving_state(env, state, *, lateral=0.0, angle=0.0):
    env.car = Car(**state["car"])
    displacement = lateral * np.array([-np.sin(env.car.heading), np.cos(env.car.heading)])
    env.car.x += float(displacement[0])
    env.car.y += float(displacement[1])
    env.car.heading += angle
    if not env.track.contains_car(env.car.corners()):
        raise ValueError("Recovery perturbation puts the car outside the road")
    env.tracker = LapTracker(env.track)
    for key, value in deepcopy(state["tracker"]).items():
        setattr(
            env.tracker,
            key,
            np.asarray(value) if key == "last_position" and value is not None else value,
        )
    if env.tracker.last_position is not None:
        env.tracker.last_position += displacement
    env.ticks, env.done = state["ticks"], False
    env.action = np.zeros(2)
    return env._observation()


def bank_digest(bank):
    body = {key: value for key, value in bank.items() if key != "sha256"}
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def validate_recovery_bank(bank):
    if (
        bank.get("version") != 1
        or bank.get("track_id") != SHANGHAI_TRACK_ID
        or bank.get("graph_id") != load_graph().graph_id
        or bank.get("sha256") != bank_digest(bank)
        or len(bank.get("states", [])) < 2
    ):
        raise ValueError("Recovery bank has incompatible track, graph, version or checksum")


@torch.inference_mode()
def build_recovery_bank(checkpoint, evaluation, stop_requested=None):
    from flydriver.learning import load_driving_controller

    torch.set_num_threads(1)
    track = Track.shanghai()
    model = load_driving_controller(checkpoint, load_graph(), track)
    start = max(evaluation["runs"], key=lambda run: run["route_distance_reached_m"])["start"]
    env = DrivingEnv(track=track)
    observation, _ = env.reset(options=start)
    states, next_mark = [], 100.0
    reference_observations, reference_actions = [], []
    steps = 0
    try:
        while not env.done:
            if stop_requested is not None and stop_requested():
                raise InterruptedError("Recovery bank collection interrupted")
            distance = env.tracker.high_water * track.length
            if distance >= next_mark:
                states.append({"distance_m": distance, **capture_driving_state(env)})
                next_mark += 40
            action = model(torch.from_numpy(observation)).numpy()
            if steps % 2 == 0:
                reference_observations.append(observation.tolist())
                reference_actions.append(action.tolist())
            observation, _, _, _, _ = env.step(action)
            steps += 1
        # Avoid starting directly at the recorded failure or awarding inherited progress.
        states = [state for state in states if state["distance_m"] < next_mark - 140]
        if len(states) < 2:
            raise ValueError("Best fly must drive farther to collect two usable recovery starts")
        bank = {
            "version": 1,
            "track_id": SHANGHAI_TRACK_ID,
            "graph_id": load_graph().graph_id,
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "start": start,
            "states": states,
            "reference_observations": reference_observations,
            "reference_actions": reference_actions,
        }
        bank["sha256"] = bank_digest(bank)
        return bank
    finally:
        env.close()
