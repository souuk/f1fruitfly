import math

import numpy as np
import pygame
import pytest

from flydriver.manual_inputs import KeyboardAssist
from flydriver.vehicle import ACTION_HZ, SUBSTEPS, Car
from flydriver.viewer import Controls


def event(controls, kind, key):
    controls.handle(pygame.event.Event(kind, key=key))


def test_steering_and_brake_build_progressively_and_straight_braking_reaches_full():
    assist = KeyboardAssist()
    steering, longitudinal = assist.sample(1, False, True)
    assert 0 < steering < 0.2
    assert -0.4 < longitudinal < 0
    assist.clear()
    for _ in range(ACTION_HZ):
        steering, longitudinal = assist.sample(0, False, True)
    assert steering == 0
    assert longitudinal == -1


def test_held_brake_trails_as_steering_builds_then_restores_on_straight():
    assist = KeyboardAssist()
    for _ in range(ACTION_HZ):
        assist.sample(0, False, True)
    braking = []
    for _ in range(ACTION_HZ):
        steering, longitudinal = assist.sample(1, False, True)
        braking.append(-longitudinal)
    assert all(a >= b for a, b in zip(braking, braking[1:], strict=False))
    assert steering == 1
    assert longitudinal == pytest.approx(-0.55)
    for _ in range(ACTION_HZ):
        steering, longitudinal = assist.sample(0, False, True)
    assert steering == 0
    assert longitudinal == -1


def test_releasing_brake_tapers_before_held_throttle_returns():
    assist = KeyboardAssist()
    for _ in range(ACTION_HZ):
        assist.sample(0, True, True)
    values = [assist.sample(0, True, False)[1] for _ in range(12)]
    assert -1 < values[0] < 0
    assert all(a <= b for a, b in zip(values, values[1:], strict=False))
    first_throttle = next(value for value in values if value > 0)
    assert first_throttle < 1
    assert values[-1] == 1
    assert assist.sample(0, False, False)[1] == 0  # Lifting throttle coasts immediately.


def test_countersteering_crosses_center_quickly_and_key_release_recenters():
    assist = KeyboardAssist()
    for _ in range(ACTION_HZ):
        assist.sample(1, False, False)
    for _ in range(5):
        steering, _ = assist.sample(-1, False, False)
    assert steering < 0
    for _ in range(ACTION_HZ):
        steering, _ = assist.sample(0, False, False)
    assert steering == 0


@pytest.mark.parametrize("reset_key", [pygame.K_r, pygame.K_p, None])
def test_reset_pause_and_focus_loss_clear_pending_brake_and_steering(reset_key):
    controls = Controls()
    event(controls, pygame.KEYDOWN, pygame.K_a)
    event(controls, pygame.KEYDOWN, pygame.K_SPACE)
    for _ in range(5):
        controls.action()
    assert controls.assist.brake > 0
    if reset_key is None:
        controls.handle(pygame.event.Event(pygame.WINDOWFOCUSLOST))
    else:
        event(controls, pygame.KEYDOWN, reset_key)
    assert controls.assist.brake == controls.assist.steering == controls.assist.throttle == 0


def test_manual_brake_turning_improves_using_the_same_physical_car(record_testsuite_property):
    headings = []
    for raw in (True, False):
        controls = Controls(raw_inputs=raw)
        car = Car(0, 0, 0, speed=60)
        event(controls, pygame.KEYDOWN, pygame.K_SPACE)
        # Start at 216 km/h, brake straight for .3 s, then hold brake+left for .6 s.
        for step in range(27):
            if step == 9:
                event(controls, pygame.KEYDOWN, pygame.K_a)
            action = controls.action()
            for _ in range(SUBSTEPS):
                car.advance(action)
        headings.append(car.heading)
        assert 0 < car.speed < 60
        record_testsuite_property(
            f"manual_brake_turn_{'raw' if raw else 'assisted'}_heading_deg",
            math.degrees(car.heading),
        )
    assert headings[1] > 1.3 * headings[0]


def test_assisted_action_stream_is_bounded_and_repeatable():
    sequences = []
    for _ in range(2):
        assist = KeyboardAssist()
        sequence = []
        for index in range(90):
            steer = 1 if index < 30 else -1 if index < 60 else 0
            sequence.append(assist.sample(steer, True, index < 60))
        sequences.append(sequence)
    np.testing.assert_array_equal(*sequences)
    assert np.max(np.abs(sequences)) <= 1
