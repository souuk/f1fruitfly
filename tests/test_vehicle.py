import numpy as np
import pytest

from flydriver.vehicle import DT, GRIP, MAX_SPEED, PHYSICS_HZ, Car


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
    assert car.steering <= 1.8 * DT
    for _ in range(120):
        car.advance(np.array([1, 1]))
        assert abs(car.yaw_rate * car.speed) <= GRIP + 1e-9
    assert car.lateral_speed < 0


def test_positive_steering_turns_left():
    car = Car(0, 0, 0, speed=10)
    advance(car, [0.4, 0], 0.4)
    assert car.heading > 0
    assert car.y > 0
    assert np.linalg.norm(car.corners()[0] - car.corners()[1]) == pytest.approx(2.2)
