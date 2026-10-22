import numpy as np
import pytest

from flydriver.vehicle import (
    DT,
    GRAVITY,
    MASS,
    MAX_SPEED,
    PHYSICS_HZ,
    STEERING_RATE,
    Car,
    available_grip,
    drive_force,
    road_load,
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
    throttle = road_load(speed) / drive_force(speed)
    advance(car, [1, throttle], 1)
    assert car.speed == pytest.approx(speed)
    radius = car.speed / car.yaw_rate
    assert radius < speed**2 / 11 * 0.65  # At least 35% tighter than the previous handling.
    assert radius >= speed**2 / available_grip(speed)
    assert abs(car.lateral_speed) < 0.03 * car.speed


def test_analog_steering_uses_available_range_and_releases_quickly():
    car = Car(0, 0, 0, speed=60)
    throttle = road_load(car.speed) / drive_force(car.speed)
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
    throttle = road_load(car.speed) / drive_force(car.speed)
    advance(car, [1, throttle], 1)
    radius = car.speed / car.yaw_rate
    advance(car, [1, -1], 1)
    assert car.speed < 45
    # Full braking shares tire grip with steering; release to use the tighter corner.
    advance(car, [1, 0], 0.3)
    assert car.speed / car.yaw_rate < radius * 0.8


def test_positive_steering_turns_left():
    car = Car(0, 0, 0, speed=10)
    advance(car, [0.4, 0], 0.4)
    assert car.heading > 0
    assert car.y > 0
    assert np.linalg.norm(car.corners()[0] - car.corners()[1]) == pytest.approx(2.0)


def test_published_mass_and_dimensions_define_the_physical_car():
    from flydriver.vehicle import CAR_LENGTH, CAR_WIDTH, WHEELBASE

    assert MASS == 798
    assert CAR_WIDTH == 2.0
    assert WHEELBASE == 3.6
    car = Car(0, 0, 0)
    assert np.ptp(car.corners()[:, 0]) == pytest.approx(CAR_LENGTH)


def test_acceleration_and_terminal_speed_match_public_f1_envelopes():
    car = Car(0, 0, 0)
    times = {}
    for tick in range(60 * PHYSICS_HZ):
        car.advance(np.array([0, 1]))
        for kph in (100, 200):
            if kph not in times and car.speed * 3.6 >= kph:
                times[kph] = (tick + 1) * DT
    assert 2.4 <= times[100] <= 2.6
    assert 4.5 <= times[200] <= 5.5
    assert 340 <= car.speed * 3.6 <= 370
    assert abs(car.acceleration) < 0.01


def test_braking_and_cornering_have_f1_scale_loads_and_share_tire_grip():
    assert 5 < available_grip(260 / 3.6) / GRAVITY <= 5.5
    car = Car(0, 0, 0, speed=300 / 3.6)
    car.advance(np.array([0, -1]))
    assert 4.5 < -car.acceleration / GRAVITY <= 5.5 + 1e-10
    coasting = Car(0, 0, 0, speed=60)
    braking = Car(0, 0, 0, speed=60)
    advance(coasting, [1, 0], 0.3)
    advance(braking, [1, -1], 0.3)
    assert abs(braking.yaw_rate * braking.speed) < abs(coasting.yaw_rate * coasting.speed)
