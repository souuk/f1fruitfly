"""Recovery audits must preserve lap-record boundaries and physical reset validity."""

import hashlib
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy

import pytest
import torch

from flydriver.best_policy import BUNDLED_POLICY_PATH
from flydriver.environment import DrivingEnv
from flydriver.rl_recovery import capture_driving_state
from scripts.audit_recovery_conditions import (
    continue_state,
    initialize_worker,
    recovery_summary,
    run_continuation,
)


def zero_actor(observation):
    return torch.zeros(2)


def test_continuation_restores_tracker_without_exposing_inherited_lap_time():
    source = DrivingEnv(max_seconds=0.2)
    env = DrivingEnv(max_seconds=0.2)
    try:
        source.reset(options={"speed": 5})
        source.step([0, 0])
        state = capture_driving_state(source)
        state["tracker"]["complete"] = True
        state["tracker"]["lap_time"] = 123.0
        original = deepcopy(state)
        result = continue_state(zero_actor, env, (0, state, 0.1, 0.004))
        assert result["legal_initial_footprint"]
        assert result["completed_remaining_route"]
        assert result["lap_time_seconds"] is None
        assert result["reason"] != "discontinuous_motion"
        assert state == original
    finally:
        source.close()
        env.close()


def test_illegal_disturbance_is_counted_separately_from_neural_failure():
    env = DrivingEnv(max_seconds=0.1)
    try:
        env.reset()
        state = capture_driving_state(env)
        result = continue_state(zero_actor, env, (0, state, 10000, 0))
        assert not result["legal_initial_footprint"]
        assert not result["completed_remaining_route"]
        assert result["lap_time_seconds"] is None
        summary = recovery_summary([result])
        assert summary["outside_road_starts"] == 1
        assert summary["legal_starts"] == summary["disturbed_legal_attempts"] == 0
    finally:
        env.close()


def test_audit_timeout_is_an_unsuccessful_continuation_with_no_lap_record():
    env = DrivingEnv(max_seconds=0.1)
    try:
        env.reset(options={"speed": 5})
        state = capture_driving_state(env)
        result = continue_state(zero_actor, env, (0, state, 0, 0))
        assert result["legal_initial_footprint"]
        assert not result["completed_remaining_route"]
        assert result["reason"] == "time_limit"
        assert result["lap_time_seconds"] is None
        assert env.simulation_time == pytest.approx(0.1)
    finally:
        env.close()


def test_cancelled_continuation_has_no_accepted_partial_score():
    env = DrivingEnv(max_seconds=0.1)
    try:
        env.reset()
        state = capture_driving_state(env)
        with pytest.raises(InterruptedError, match="no partial result"):
            continue_state(zero_actor, env, (0, state, 0, 0), stop_requested=lambda: True)
        assert env.ticks == 0
    finally:
        env.close()


def test_recovery_summary_keeps_controls_and_disturbed_legal_starts_distinct():
    rows = [
        {
            "legal_initial_footprint": True,
            "lateral_displacement_m": lateral,
            "heading_displacement_rad": angle,
            "completed_remaining_route": success,
        }
        for lateral, angle, success in ((0, 0, True), (-0.5, 0, False), (0, 0.02, True))
    ]
    assert recovery_summary(rows) == {
        "attempts": 3,
        "legal_starts": 3,
        "outside_road_starts": 0,
        "completed_remaining_routes": 2,
        "control_completed": 1,
        "control_attempts": 1,
        "disturbed_completed": 1,
        "disturbed_legal_attempts": 2,
    }


def test_spawned_audit_worker_cancels_and_remains_usable():
    env = DrivingEnv()
    try:
        env.reset(options={"speed": 5})
        state = capture_driving_state(env)
    finally:
        env.close()
    state["ticks"] = 600 * 120 - 4
    context = multiprocessing.get_context("spawn")
    stop = context.Event()
    stop.set()
    with ProcessPoolExecutor(
        max_workers=1,
        mp_context=context,
        initializer=initialize_worker,
        initargs=(
            str(BUNDLED_POLICY_PATH),
            hashlib.sha256(BUNDLED_POLICY_PATH.read_bytes()).hexdigest(),
            stop,
        ),
    ) as pool:
        with pytest.raises(InterruptedError, match="no partial result"):
            pool.submit(run_continuation, (0, state, 0, 0)).result(timeout=30)
        stop.clear()
        result = pool.submit(run_continuation, (0, state, 0, 0)).result(timeout=30)
    assert result["legal_initial_footprint"]
    assert result["reason"] == "time_limit"
    assert result["lap_time_seconds"] is None
