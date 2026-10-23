"""Measure Shanghai footprint margins and controlled perturbations without training."""

from __future__ import annotations

import argparse
import copy
import hashlib
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from shapely.geometry import Point, Polygon

from flydriver.environment import DrivingEnv
from flydriver.graph import load_graph
from flydriver.learning import full_lap_starts, load_driving_controller, write_report
from flydriver.rl_environment import CurriculumEnv
from flydriver.teacher import TeacherDriver
from flydriver.track import SHANGHAI_TRACK_ID, Track
from flydriver.vehicle import (
    GRAVITY,
    MASS,
    MAX_BRAKING_G,
    Car,
    available_grip,
    drive_force,
    road_load,
)

COLUMNS = (
    "time_s",
    "distance_m",
    "x_m",
    "y_m",
    "speed_kmh",
    "clearance_m",
    "offset_m",
    "heading_error_deg",
    "steer",
    "pedal",
    "left_ray_m",
    "right_ray_m",
    "forward_ray_m",
    "yaw_rate",
    "grip_fraction_used_longitudinally",
)


def footprint_margin(env):
    corners = env.car.corners()
    footprint = Polygon(corners)
    if env.track.road.covers(footprint):
        return float(env.track.road.boundary.distance(footprint))
    return -max(float(env.track.road.distance(Point(point))) for point in corners)


def capture(env):
    return {
        "car": asdict(env.car),
        "ticks": env.ticks,
        "tracker": copy.deepcopy({k: v for k, v in vars(env.tracker).items() if k != "track"}),
    }


def restore(track, state, lateral=0.0, angle=0.0):
    env = DrivingEnv(track=track)
    env.reset()
    env.car = Car(**state["car"])
    displacement = lateral * np.array([-np.sin(env.car.heading), np.cos(env.car.heading)])
    env.car.x += displacement[0]
    env.car.y += displacement[1]
    env.car.heading += np.radians(angle)
    env.ticks = state["ticks"]
    for key, value in copy.deepcopy(state["tracker"]).items():
        setattr(env.tracker, key, value)
    if env.tracker.last_position is not None:
        env.tracker.last_position += displacement
    assert track.contains_car(env.car.corners()), "Perturbation starts outside road"
    return env


@torch.inference_mode()
def drive(model, env, *, save_states=False, cap=None, teacher_pedal=False):
    rows, states = [], {}
    teacher = TeacherDriver(env.track) if teacher_pedal else None
    obs = env._observation()
    while not env.done:
        action = model(torch.from_numpy(obs)).numpy()
        if cap and env.car.speed >= cap:
            action[1] = -1
        if teacher is not None:
            action[1] = teacher.action(env.car)[1]
        route, offset, _ = env.track.project(env.car.position)
        heading = float(env.track.sample(route)[1])
        error = (env.car.heading - heading + np.pi) % (2 * np.pi) - np.pi
        longitudinal = drive_force(env.car.speed) * max(float(action[1]), 0) - min(
            0.95 * MASS * available_grip(env.car.speed),
            MAX_BRAKING_G * GRAVITY * MASS - road_load(env.car.speed),
        ) * max(-float(action[1]), 0)
        distance = env.tracker.high_water * env.track.length
        rows.append(
            [
                env.simulation_time,
                distance,
                env.car.x,
                env.car.y,
                env.car.speed * 3.6,
                footprint_margin(env),
                float(offset),
                np.degrees(error),
                *action.tolist(),
                env.rays[-1],
                env.rays[0],
                env.rays[8],
                env.car.yaw_rate,
                abs(longitudinal) / (MASS * available_grip(env.car.speed)),
            ]
        )
        if save_states:
            for mark in (500, 1000, 1400):
                if distance >= mark and mark not in states:
                    states[mark] = capture(env)
        obs, _, _, _, _ = env.step(action)
    trace = np.asarray(rows)
    previous = trace[trace[:, 0] <= env.simulation_time - 1]
    last_second = trace[trace[:, 0] >= env.simulation_time - 1]
    summary = {
        "distance_m": env.tracker.high_water * env.track.length,
        "reason": env.tracker.reason,
        "lap_complete": env.tracker.complete,
        "seconds": env.simulation_time,
        "failure_speed_kmh": env.car.speed * 3.6,
        "failure_offset_m": float(env.track.project(env.car.position)[1]),
        "minimum_margin_before_last_second_m": float(previous[:, 5].min())
        if len(previous)
        else None,
        "fraction_below_half_m_before_last_second": float(np.mean(previous[:, 5] < 0.5))
        if len(previous)
        else None,
        "fraction_full_throttle": float(np.mean(trace[:, 9] > 0.99)),
        "fraction_braking": float(np.mean(trace[:, 9] < -0.01)),
        "maximum_abs_steering": float(abs(trace[:, 8]).max()),
        "last_second_mean_steering": float(last_second[:, 8].mean()),
        "last_second_mean_pedal": float(last_second[:, 9].mean()),
        "last_second_mean_longitudinal_grip_fraction": float(last_second[:, 14].mean()),
        "last_second": [dict(zip(COLUMNS, row.tolist(), strict=True)) for row in last_second[::5]],
        "terminal_corners": [
            {"corner": name, "outside_m": float(env.track.road.distance(Point(point)))}
            for name, point in zip(
                ("front_left", "front_right", "rear_right", "rear_left"),
                env.car.corners(),
                strict=True,
            )
        ],
    }
    return summary, trace, states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="append", required=True, help="NAME=PATH")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    track, graph = Track.shanghai(), load_graph()
    report = {
        "track_id": SHANGHAI_TRACK_ID,
        "graph_id": graph.graph_id,
        "trace_columns": COLUMNS,
        "models": {},
        "counterfactuals": [],
    }
    traces, best_states, best_model = {}, {}, None
    for index, item in enumerate(args.checkpoint):
        name, value = item.split("=", 1)
        path = Path(value)
        model = load_driving_controller(path, graph, track)
        results = []
        for run, start in enumerate(full_lap_starts()):
            env = DrivingEnv(track=track)
            env.reset(options=start)
            result, trace, states = drive(model, env, save_states=index == 0 and run == 8)
            result.update(start=start, run=run + 1)
            results.append(result)
            traces[f"{name}_{run + 1}"] = trace
            if index == 0 and run == 8:
                best_states, best_model = states, model
            env.close()
        report["models"][name] = {
            "checkpoint": path.as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "runs": results,
            "mean_m": float(np.mean([r["distance_m"] for r in results])),
        }
        print(name, report["models"][name]["mean_m"], flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output.with_suffix(".npz"), **traces)
    write_report(args.output, report)

    for distance, state in best_states.items():
        for lateral, angle in ((0, 0), (-0.1, 0), (0.1, 0), (0, -0.25), (0, 0.25)):
            env = restore(track, state, lateral, angle)
            result, _, _ = drive(best_model, env)
            result.update(
                from_distance_m=distance, lateral_shift_m=lateral, heading_shift_deg=angle
            )
            report["counterfactuals"].append(result)
            env.close()
    write_report(args.output, report)
    print("Perturbations finished", flush=True)
    report["same_observation_actions"] = []
    with torch.inference_mode():
        for distance, state in best_states.items():
            env = restore(track, state)
            observation = torch.from_numpy(env._observation())
            actions = {}
            for name, metadata in report["models"].items():
                model = load_driving_controller(Path(metadata["checkpoint"]), graph, track)
                actions[name] = model(observation).tolist()
            report["same_observation_actions"].append(
                {"distance_m": distance, "speed_kmh": env.car.speed * 3.6, "actions": actions}
            )
            env.close()
    write_report(args.output, report)
    # Diagnostic interventions use geometry/braking assistance, never promotion evidence.
    report["assisted_diagnostics"] = []
    for item in args.checkpoint[:2]:
        name, value = item.split("=", 1)
        model = load_driving_controller(Path(value), graph, track)
        for mode in ("cap_22_mps", "teacher_pedal"):
            env = DrivingEnv(track=track, max_seconds=180)
            env.reset(options=full_lap_starts()[8])
            result, _, _ = drive(
                model,
                env,
                cap=22 if mode == "cap_22_mps" else None,
                teacher_pedal=mode == "teacher_pedal",
            )
            result.update(model=name, mode=mode, start_number=9)
            report["assisted_diagnostics"].append(result)
            env.close()
    write_report(args.output, report)
    env = CurriculumEnv(stage=0)
    teacher = TeacherDriver(env.env.track)
    teacher_sections = []
    for gate in range(32):
        env.reset(options={"start_gate": gate, "speed": 7.0})
        while not env.env.done:
            _, _, _, _, info = env.step(teacher.action(env.env.car))
        teacher_sections.append(
            {
                "gate": gate,
                "success": info["section_success"],
                "distance_m": info["reward_distance_m"],
            }
        )
    env.close()
    report["teacher_assisted_sections"] = teacher_sections
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output.with_suffix(".npz"), **traces)
    write_report(args.output, report)
    print("Saved", args.output, flush=True)


if __name__ == "__main__":
    main()
