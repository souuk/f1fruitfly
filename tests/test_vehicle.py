import numpy as np
import pytest

from flydriver.vehicle import (
    DT,
    MAX_SPEED,
    PHYSICS_HZ,
    STEERING_RATE,
    Car,
    available_grip,
    steering_limit,
)


def advance(car, action, seconds):
    for _ in range(int(seconds * PHYSICS_HZ)):
        car.advance(np.array(action))


def test_partial_throttle_can_start_from_rest():
    car = Car(0, 0, 0)
    advance(car, [0, 0.25], 1)
    assert car.speed > 1
    assert car.x > 0


def test_acceleration_drag_and_braking():
    car = Car(0, 0, 0)
    advance(car, [0, 1], 3)
    speed = car.speed
    assert 20 < speed < MAX_SPEED
    advance(car, [0, 0], 1)
    assert car.speed < speed
    advance(car, [0, -1], 5)
    assert car.speed == 0
    x = car.x
    advance(car, [0, -1], 1)
    assert car.x == x


def test_grip_limits_cornering_and_steering_is_gradual():
    car = Car(0, 0, 0, speed=60)
    car.advance(np.array([1, 1]))
    assert car.steering <= STEERING_RATE * DT
    for _ in range(120):
        car.advance(np.array([1, 1]))
        assert abs(car.yaw_rate * car.speed) <= available_grip(car.speed) + 1e-9
    assert car.lateral_speed < 0


@pytest.mark.parametrize("speed", [30, 45, 60, 75])
def test_high_speed_turns_remain_usable_without_unlimited_grip(speed):
    car = Car(0, 0, 0, speed=speed)
    # Balance drag so this measures a steady-speed corner, not braking into it.
    throttle = (0.35 + 0.0014 * speed**2) / 9
    advance(car, [1, throttle], 1)
    assert car.speed == pytest.approx(speed)
    radius = car.speed / car.yaw_rate
    assert radius < speed**2 / 11 * 0.65  # At least 35% tighter than the previous handling.
    assert radius >= speed**2 / available_grip(speed)
    assert abs(car.lateral_speed) < 0.03 * car.speed


def test_analog_steering_uses_available_range_and_releases_quickly():
    car = Car(0, 0, 0, speed=60)
    throttle = (0.35 + 0.0014 * car.speed**2) / 9
    advance(car, [0.5, throttle], 1)
    assert car.steering == pytest.approx(0.5 * steering_limit(car.speed))
    half_yaw = car.yaw_rate
    advance(car, [1, throttle], 1)
    assert 1.95 < car.yaw_rate / half_yaw < 2.05
    advance(car, [0, throttle], 0.25)
    assert abs(car.yaw_rate) < half_yaw * 0.15
    advance(car, [-1, throttle], 0.25)
    assert car.yaw_rate < -half_yaw


def test_braking_still_tightens_the_turning_radius():
    car = Car(0, 0, 0, speed=60)
    throttle = (0.35 + 0.0014 * car.speed**2) / 9
    advance(car, [1, throttle], 1)
    radius = car.speed / car.yaw_rate
    advance(car, [1, -1], 1)
    assert car.speed < 45
    assert car.speed / car.yaw_rate < radius * 0.8


def test_positive_steering_turns_left():
    car = Car(0, 0, 0, speed=10)
    advance(car, [0.4, 0], 0.4)
    assert car.heading > 0
    assert car.y > 0
    assert np.linalg.norm(car.corners()[0] - car.corners()[1]) == pytest.approx(2.2)
