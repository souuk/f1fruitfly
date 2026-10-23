"""Offline teacher handoffs distinguish steering and pedal failures at saved fly states."""

from __future__ import annotations

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from flydriver.best_policy import BestPolicyStore
from flydriver.environment import DrivingEnv
from flydriver.graph import load_graph
from flydriver.learning import load_driving_controller, write_report
from flydriver.racing import DEFAULT_RACING_PLAN, RacingTeacher
from flydriver.rl_recovery import capture_driving_state, restore_driving_state
from flydriver.teacher import TeacherDriver
from flydriver.track import SHANGHAI_TRACK_ID, Track


@torch.inference_mode()
def handoff(job):
    checkpoint, state, mode, mark = job
    torch.set_num_threads(1)
    env = DrivingEnv(track=Track.shanghai(), max_seconds=180)
    env.reset()
    observation = restore_driving_state(env, state)
    env.max_ticks += env.ticks
    actor = load_driving_controller(Path(checkpoint), load_graph(), env.track)
    racing = RacingTeacher.load(DEFAULT_RACING_PLAN, env.track)
    cautious = TeacherDriver(env.track)
    initial = None
    while not env.done and env.tracker.high_water * env.track.length < 2100:
        neural = actor(torch.from_numpy(observation)).numpy()
        target = racing.action(env.car)
        applied = neural.copy()
        if mode == "racing":
            applied = target
        elif mode == "racing_pedal":
            applied[1] = target[1]
        elif mode == "racing_steer":
            applied[0] = target[0]
        elif mode == "cautious":
            applied = cautious.action(env.car)
        if initial is None:
            initial = {
                "speed_kmh": env.car.speed * 3.6,
                "neural": neural.tolist(),
                "racing": target.tolist(),
                "applied": applied.tolist(),
            }
        observation, _, _, _, _ = env.step(applied)
    result = {
        "from_distance_m": mark,
        "mode": mode,
        "initial": initial,
        "route_distance_reached_m": env.tracker.high_water * env.track.length,
        "passed_2100m": bool(
            env.tracker.valid and env.tracker.high_water * env.track.length >= 2100
        ),
        "reason": env.tracker.reason or "probe_target",
        "training_diagnostic_only": True,
    }
    env.close()
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    store = BestPolicyStore(load_graph())
    env = DrivingEnv(track=Track.shanghai())
    actor = load_driving_controller(store.checkpoint, load_graph(), env.track)
    start = max(store.state["evaluation"]["runs"], key=lambda r: r["route_distance_reached_m"])[
        "start"
    ]
    observation, _ = env.reset(options=start)
    states = {}
    while not env.done:
        for mark in (800, 1000, 1200, 1400, 1500):
            if env.tracker.high_water * env.track.length >= mark and mark not in states:
                states[mark] = capture_driving_state(env)
        observation, _, _, _, _ = env.step(actor(torch.from_numpy(observation)).numpy())
    env.close()
    jobs = [
        (str(store.checkpoint.resolve()), state, mode, mark)
        for mark, state in states.items()
        for mode in ("neural", "racing", "racing_pedal", "racing_steer", "cautious")
    ]
    with ProcessPoolExecutor(
        max_workers=4, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        results = list(pool.map(handoff, jobs))
    write_report(
        args.output,
        {
            "track_id": SHANGHAI_TRACK_ID,
            "checkpoint": store.state,
            "start": start,
            "results": results,
        },
    )
    for result in results:
        print(
            result["from_distance_m"],
            result["mode"],
            round(result["route_distance_reached_m"], 1),
            result["passed_2100m"],
        )


if __name__ == "__main__":
    main()
