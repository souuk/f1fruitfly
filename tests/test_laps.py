import numpy as np
import pytest

from flydriver.laps import LapTracker
from flydriver.track import Track
from flydriver.vehicle import DT


@pytest.fixture
def circle():
    angle = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    return Track(np.column_stack((np.cos(angle), np.sin(angle))) * 100, width=20)


def follow(tracker, start, end, *, step=0.5, time=0):
    distances = np.linspace(start, end, max(2, int(abs(end - start) / step) + 1))
    gained = 0
    for previous, distance in zip(distances[:-1], distances[1:], strict=True):
        time += DT
        old, new = tracker.track.sample(previous)[0], tracker.track.sample(distance)[0]
        gained += tracker.update(old, new, time, distance % tracker.track.length)
        if not tracker.valid:
            break
    return time, gained


def test_a_full_forward_lap_requires_all_gates_and_finishes_once(circle):
    tracker = LapTracker(circle)
    _, gained = follow(tracker, -5, circle.length + 2)
    assert tracker.valid and tracker.started and tracker.complete
    assert tracker.passed == 32
    assert tracker.progress == pytest.approx(1)
    assert gained == pytest.approx(1)
    assert tracker.lap_time > 0
    assert tracker.update(circle.sample(2)[0], circle.sample(2.1)[0], 100, 2.1) == 0


@pytest.mark.parametrize("start_gate", [1, 8, 20, 31])
def test_rotated_starts_require_a_whole_ordered_lap(circle, start_gate):
    tracker = LapTracker(circle, start_gate=start_gate)
    origin = circle.length * start_gate / 32
    time, gained = follow(tracker, origin - 5, origin + circle.length / 2)
    assert tracker.valid and tracker.started and not tracker.complete
    assert tracker.progress == pytest.approx(0.5, abs=0.001)
    _, remaining = follow(
        tracker, origin + circle.length / 2, origin + circle.length + 2, time=time
    )
    assert tracker.valid and tracker.complete
    assert tracker.passed == 32
    assert gained + remaining == pytest.approx(1)


def test_crossing_start_backwards_never_arms_timer(circle):
    tracker = LapTracker(circle)
    follow(tracker, 2, -2)
    assert not tracker.valid
    assert tracker.reason == "wrong_direction"
    assert not tracker.started and not tracker.complete


def test_skipping_start_and_crossing_a_later_gate_is_invalid(circle):
    tracker = LapTracker(circle)
    gate = circle.length / 32
    follow(tracker, gate - 2, gate + 2)
    assert not tracker.valid
    assert tracker.reason == "missed_checkpoint"
    assert not tracker.complete


def test_teleport_and_discontinuous_old_positions_are_rejected(circle):
    tracker = LapTracker(circle)
    follow(tracker, -5, -4)
    tracker.update(circle.sample(-4)[0], circle.sample(100)[0], 1, 100)
    assert tracker.reason == "discontinuous_motion"
    tracker = LapTracker(circle)
    follow(tracker, -5, -4)
    tracker.update(circle.sample(40)[0], circle.sample(40.1)[0], 1, 40.1)
    assert tracker.reason == "discontinuous_motion"


def test_oscillating_does_not_award_progress_twice(circle):
    tracker = LapTracker(circle)
    time, initial = follow(tracker, -5, 5)
    time, backward = follow(tracker, 5, 3, time=time)
    _, repeated = follow(tracker, 3, 5, time=time)
    assert tracker.valid
    assert initial > 0
    assert backward == 0
    assert repeated == pytest.approx(0)


def test_crossing_outside_road_gate_does_not_count(circle):
    tracker = LapTracker(circle)
    center = circle.gate_positions[0]
    tangent = circle.gate_tangents[0]
    left = np.array([-tangent[1], tangent[0]])
    point = center + left * 30
    tracker.update(point - tangent * 0.2, point + tangent * 0.2, DT, 0.2)
    assert not tracker.started
    assert tracker.lap_time is None
