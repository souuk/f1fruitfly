import numpy as np
import pytest

from flydriver.environment import DrivingEnv
from flydriver.learning import evaluate
from flydriver.racing import (
    RacingConfig,
    RacingTeacher,
    optimize_line,
    optimize_teacher,
    visible_line_offsets,
)
from flydriver.track import SHANGHAI_TRACK_ID, Track
from flydriver.vehicle import MAX_SPEED, Car, drive_force, road_load, terminal_speed


@pytest.fixture(scope="module")
def line():
    track = Track.shanghai()
    offsets, report = optimize_line(track, iterations=50)
    return track, offsets, report


def test_line_search_improves_time_proxy_within_road(line):
    track, offsets, report = line
    assert report["best_proxy_cost"] < report["initial_proxy_cost"]
    assert (offsets >= -track.half_widths[:, 0] + 2).all()
    assert (offsets <= track.half_widths[:, 1] - 2).all()
    assert np.std(offsets) > 0.1


def test_racing_profile_has_no_250_cruise_cap_and_is_periodic(line):
    track, offsets, _ = line
    teacher = RacingTeacher(track, offsets)
    assert teacher.speed_profile.max() > 300 / 3.6
    assert teacher.speed_profile.max() <= MAX_SPEED
    assert teacher.speed_profile.min() > 0
    assert teacher.target_speed(-1, 30) == pytest.approx(teacher.target_speed(track.length - 1, 30))
    assert np.isfinite(teacher.action(_car())).all()


def _car():
    env = DrivingEnv()
    env.reset()
    return env.car


def test_plan_round_trip_and_track_identity(line, tmp_path):
    track, offsets, _ = line
    teacher = RacingTeacher(track, offsets)
    path = tmp_path / "teacher.npz"
    teacher.save(path)
    restored = RacingTeacher.load(path, track)
    np.testing.assert_array_equal(restored.points, teacher.points)
    np.testing.assert_array_equal(restored.speed_profile, teacher.speed_profile)
    other = Track(track.center * 1.01)
    with pytest.raises(ValueError, match="track"):
        RacingTeacher.load(path, other)


def test_visible_line_centers_on_long_straights_and_round_trips(line, tmp_path):
    from dataclasses import replace

    track, offsets, _ = line
    config = replace(RacingConfig(), visibility_distance=100)
    driver = RacingTeacher(track, offsets, config)
    driven = visible_line_offsets(track, offsets, 100)
    assert abs(driven).sum() < abs(offsets).sum()
    path = tmp_path / "visible.npz"
    driver.save(path)
    restored = RacingTeacher.load(path, track)
    np.testing.assert_array_equal(driver.points, restored.points)
    np.testing.assert_array_equal(driver.speed_profile, restored.speed_profile)
    assert restored.config.visibility_distance == 100


@pytest.mark.parametrize(
    "options",
    [
        {"grip_fraction": 1.1},
        {"brake_fraction": 0},
        {"lookahead_seconds": np.nan},
        {"line_blend": -1},
    ],
)
def test_invalid_racing_settings(options):
    with pytest.raises(ValueError):
        RacingConfig(**options)


def test_invalid_local_gains_and_line_are_rejected(line):
    track, offsets, _ = line
    with pytest.raises(ValueError):
        RacingTeacher(track, offsets, speed_gains=np.ones(31))
    with pytest.raises(ValueError):
        RacingTeacher(track, offsets * np.nan)


def test_search_keeps_fastest_valid_lap_and_saves_interrupted_work(monkeypatch, tmp_path):
    from flydriver import learning, racing

    monkeypatch.setattr(
        racing, "optimize_line", lambda track, **kw: (np.zeros(len(track.center)), {})
    )
    results = iter([(True, 140), (True, 135), (False, None), (True, 138)])

    def measured(*args, **kwargs):
        try:
            valid, seconds = next(results)
        except StopIteration:
            raise KeyboardInterrupt from None
        return {
            "lap_complete": valid,
            "lap_time_seconds": seconds,
            "termination_reason": "lap_complete" if valid else "off_track",
            "route_distance_reached_m": 5451 if valid else 1000,
        }

    monkeypatch.setattr(learning, "rollout", measured)
    path = tmp_path / "teacher.npz"
    report = optimize_teacher(path, trials=0, line_iterations=1)
    assert report["best_lap_time_seconds"] == 135
    assert report["track_id"] == SHANGHAI_TRACK_ID
    assert report["interrupted"]
    assert [trial["accepted"] for trial in report["trials"]] == [True, True, False, False]
    saved = RacingTeacher.load(path, Track.shanghai())
    assert saved.config.grip_fraction == pytest.approx(0.90)
    assert saved.config.line_blend == 1


def test_racing_teacher_cannot_inject_a_learned_evaluation(small_graph, tmp_path):
    with pytest.raises(ValueError, match="requires --teacher"):
        evaluate(small_graph, None, teacher_plan=tmp_path / "teacher.npz")


def test_reset_accepts_speeds_above_old_cruise_target():
    env = DrivingEnv()
    observation, _ = env.reset(options={"speed": 320 / 3.6})
    assert env.observation_space.contains(observation)
    assert env.car.speed * 3.6 == pytest.approx(320)


def test_power_and_drag_determine_terminal_speed_without_a_hard_clamp():
    terminal = terminal_speed()
    assert 330 < terminal * 3.6 < 370
    assert drive_force(terminal) == pytest.approx(road_load(terminal))
    car = Car(0, 0, 0, speed=MAX_SPEED + 5)
    car.advance(np.array([0, 1]))
    assert MAX_SPEED < car.speed < MAX_SPEED + 5
