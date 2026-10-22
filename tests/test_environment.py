import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from flydriver.environment import OBSERVATION_NAMES, DrivingEnv
from flydriver.vehicle import ACTION_HZ, PHYSICS_HZ


def test_gymnasium_contract_and_sensor_shape():
    env = DrivingEnv()
    check_env(env, skip_render_check=True)
    observations, _ = env.reset(seed=7)
    assert observations.dtype == np.float32
    assert len(OBSERVATION_NAMES) == 20
    assert env.observation_space.contains(observations)
    assert (observations[:17] > 0).all()
    env.step([0, 0.5])
    assert env.ticks == PHYSICS_HZ // ACTION_HZ


def test_identical_inputs_produce_identical_trajectories():
    env = DrivingEnv()
    paths = []
    for _ in range(2):
        env.reset(seed=17)
        states = []
        for index in range(100):
            obs, reward, terminated, truncated, info = env.step([0.005 * np.sin(index), 0.35])
            states.append(np.r_[env.car.position, env.car.heading, env.car.speed, obs, reward])
            assert not terminated and not truncated
        paths.append(states)
    np.testing.assert_array_equal(paths[0], paths[1])
    assert info["lap_started"]


def test_off_track_terminates_and_requires_reset():
    env = DrivingEnv()
    env.reset()
    env.car.x += 10000
    _, _, terminated, truncated, info = env.step([0, 0])
    assert terminated and not truncated
    assert not info["lap_valid"]
    assert info["termination_reason"] == "off_track"
    with pytest.raises(RuntimeError, match="reset"):
        env.step([0, 0])
    env.reset()
    assert env.step([0, 0])[4]["lap_valid"]


def test_time_limit_is_truncation_and_reset_clears_attempt():
    env = DrivingEnv(max_seconds=0.05)
    env.reset()
    env.step([0, 0])
    _, _, terminated, truncated, info = env.step([0, 0])
    assert truncated and not terminated
    assert info["termination_reason"] == "time_limit"
    _, info = env.reset()
    assert info["simulation_time"] == 0
    assert info["checkpoints_passed"] == 0
    assert not info["lap_started"]


@pytest.mark.parametrize("action", [[0], [0, np.nan], [0, np.inf], [[0, 1]]])
def test_invalid_actions_are_rejected(action):
    env = DrivingEnv()
    env.reset()
    with pytest.raises(ValueError, match="two finite"):
        env.step(action)
