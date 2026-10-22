"""AMR24-sized bicycle model, calibrated to public F1 performance envelopes.

Published dimensions and all estimated dynamics are distinguished in docs/vehicle-reference.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

PHYSICS_HZ = 120
ACTION_HZ = 30
SUBSTEPS = PHYSICS_HZ // ACTION_HZ
DT = 1 / PHYSICS_HZ
REFERENCE_CAR = "Aston Martin AMR24 (2024)"
GRAVITY = 9.80665
MASS = 798.0  # Published including driver, excluding fuel; fixed low-fuel reference.
CAR_WIDTH = 2.0  # Published overall width.
WHEELBASE = 3.6  # Published maximum, chosen for this reference model.
CAR_LENGTH = 5.6  # Estimated collision envelope; no exact AMR24 length is published.
MAX_SPEED = 370 / 3.6  # Sensor normalization / reset reference, not a speed limiter.
MAX_LATERAL_SPEED = 12.0
MAX_YAW_RATE = 3.0
# Estimated dry-slick/aero parameters, not team telemetry or confidential coefficients.
AIR_DENSITY = 1.225
DRAG_AREA = 1.10
DOWNFORCE_AREA = 5.7
TYRE_FRICTION = 1.55
GRIP = TYRE_FRICTION * GRAVITY
MAX_LATERAL_G = 5.5
MAX_BRAKING_G = 5.5
WHEEL_POWER = 635_000.0
DRIVEN_GRIP_FRACTION = 0.66
ROLLING_RESISTANCE = 0.015
STEERING_RATE = 2.4
MAX_STEERING = 0.50


def available_grip(speed: float) -> float:
    """Dry tire/aero envelope, capped at an estimated 5.5 lateral G."""
    normal_load = MASS * GRAVITY + 0.5 * AIR_DENSITY * DOWNFORCE_AREA * speed**2
    return min(TYRE_FRICTION * normal_load / MASS, MAX_LATERAL_G * GRAVITY)


def road_load(speed: float) -> float:
    """Rolling resistance and aerodynamic drag in newtons."""
    return MASS * GRAVITY * ROLLING_RESISTANCE + 0.5 * AIR_DENSITY * DRAG_AREA * speed**2


def drive_force(speed: float) -> float:
    """Effective wheel power with a launch/rear-traction limit; no discrete gear simulation."""
    return min(WHEEL_POWER / max(speed, 1.0), MASS * DRIVEN_GRIP_FRACTION * available_grip(speed))


def terminal_speed() -> float:
    """Steady full-throttle speed from available power versus road load."""
    lower, upper = 1.0, 2.0
    while drive_force(upper) > road_load(upper):
        upper *= 2
    for _ in range(60):
        middle = (lower + upper) / 2
        if drive_force(middle) > road_load(middle):
            lower = middle
        else:
            upper = middle
    return (lower + upper) / 2


def steering_limit(speed: float) -> float:
    """Map full input to usable grip instead of wasting most input on saturated steering."""
    yaw_limit = min(MAX_YAW_RATE, available_grip(speed) / max(speed, 1.0))
    return min(MAX_STEERING, math.atan(WHEELBASE * yaw_limit / max(speed, 1.0)))


@dataclass
class Car:
    x: float
    y: float
    heading: float
    speed: float = 0.0
    lateral_speed: float = 0.0
    yaw_rate: float = 0.0
    steering: float = 0.0
    acceleration: float = 0.0

    @property
    def position(self) -> np.ndarray:
        return np.array([self.x, self.y])

    def corners(self) -> np.ndarray:
        forward = np.array([math.cos(self.heading), math.sin(self.heading)])
        left = np.array([-forward[1], forward[0]])
        return self.position + np.array(
            [
                forward * CAR_LENGTH / 2 + left * CAR_WIDTH / 2,
                forward * CAR_LENGTH / 2 - left * CAR_WIDTH / 2,
                -forward * CAR_LENGTH / 2 - left * CAR_WIDTH / 2,
                -forward * CAR_LENGTH / 2 + left * CAR_WIDTH / 2,
            ]
        )

    def advance(self, action: np.ndarray) -> None:
        longitudinal = float(action[1])
        load = road_load(self.speed)
        grip = available_grip(self.speed)
        drive = drive_force(self.speed) * max(longitudinal, 0)
        brake_limit = min(0.95 * MASS * grip, MAX_BRAKING_G * GRAVITY * MASS - load)
        brake = max(brake_limit, 0) * max(-longitudinal, 0)
        previous_speed = self.speed
        self.speed = max(0.0, self.speed + (drive - brake - load) / MASS * DT)
        self.acceleration = (self.speed - previous_speed) / DT
        target = float(action[0]) * steering_limit(self.speed)
        self.steering += float(
            np.clip(target - self.steering, -STEERING_RATE * DT, STEERING_RATE * DT)
        )
        requested_yaw = self.speed * math.tan(self.steering) / WHEELBASE
        # Tire force used for accelerating/braking is unavailable for cornering.
        used_grip = min(abs(drive - brake) / (MASS * grip), 1.0)
        lateral_grip = available_grip(self.speed) * math.sqrt(max(0, 1 - used_grip**2))
        yaw_limit = min(MAX_YAW_RATE, lateral_grip / max(self.speed, 1.0))
        desired_yaw = float(np.clip(requested_yaw, -yaw_limit, yaw_limit))
        self.yaw_rate += (desired_yaw - self.yaw_rate) * (1 - math.exp(-12 * DT))
        self.yaw_rate = float(np.clip(self.yaw_rate, -yaw_limit, yaw_limit))
        # Small, damped outward slip follows actual cornering load, not excess key hold.
        desired_slip = -0.025 * self.yaw_rate * self.speed
        self.lateral_speed += (desired_slip - self.lateral_speed) * (1 - math.exp(-8 * DT))
        if self.speed < 0.03 and longitudinal <= 0:
            self.speed = self.lateral_speed = self.yaw_rate = 0.0
        self.heading = (self.heading + self.yaw_rate * DT + math.pi) % (2 * math.pi) - math.pi
        cosine, sine = math.cos(self.heading), math.sin(self.heading)
        self.x += (cosine * self.speed - sine * self.lateral_speed) * DT
        self.y += (sine * self.speed + cosine * self.lateral_speed) * DT
