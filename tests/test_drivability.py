"""Physical feasibility fixture, not a shipped teacher, policy, or training pipeline."""

import math

import numpy as np

from flydriver.environment import DrivingEnv
from flydriver.learning import track_id
from flydriver.vehicle import GRIP, WHEELBASE, steering_limit


def test_shanghai_can_be_completed_using_only_physical_actions(record_testsuite_property):
    env = DrivingEnv(max_seconds=600)
    env.reset(seed=7)
    for _step_index in range(18_000):
        route = float(env.track.project(env.car.position)[0])
        lookahead = max(9, 0.65 * env.car.speed)
        target = env.track.sample(route + lookahead)[0]
        offset = target - env.car.position
        angle = math.atan2(offset[1], offset[0]) - env.car.heading
        steering = math.atan2(2 * WHEELBASE * math.sin(angle), lookahead) / steering_limit(
            env.car.speed
        )
        headings = env.track.sample(route + np.arange(5, 65, 5))[1]
        curvature = max(abs(np.diff(np.unwrap(headings))) / 5)
        target_speed = np.clip(math.sqrt(0.6 * GRIP / max(curvature, 0.002)), 7, 24)
        longitudinal = np.clip((target_speed - env.car.speed) * 0.65, -1, 1)
        _, _, terminated, truncated, info = env.step([steering, longitudinal])
        if terminated or truncated:
            break
    assert info["lap_valid"], info
    assert info["lap_complete"], info
    assert info["checkpoints_passed"] == 32
    assert 200 < info["lap_time"] < 600
    assert not truncated
    record_testsuite_property("shanghai_physical_lap_time_seconds", float(info["lap_time"]))
    record_testsuite_property("shanghai_track_id", track_id(env.track))
    record_testsuite_property("shanghai_physical_lap_checkpoints", info["checkpoints_passed"])
    record_testsuite_property("shanghai_physical_lap_action_steps", _step_index + 1)
