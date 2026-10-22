"""Deterministic fixed-step bicycle approximation with a simple lateral grip budget."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

PHYSICS_HZ = 120
ACTION_HZ = 30
SUBSTEPS = PHYSICS_HZ // ACTION_HZ
DT = 1 / PHYSICS_HZ
MAX_SPEED = 85.0
MAX_LATERAL_SPEED = 12.0
MAX_YAW_RATE = 3.0
GRIP = 11.0
CAR_LENGTH = 4.8
CAR_WIDTH = 2.2
WHEELBASE = 3.2
MAX_STEERING = 0.50


@dataclass
class Car:
    x: float
    y: float
    heading: float
    speed: float = 0.0
    lateral_speed: float = 0.0
    yaw_rate: float = 0.0
    steering: float = 0.0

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
        target = float(action[0]) * MAX_STEERING
        self.steering += float(np.clip(target - self.steering, -1.8 * DT, 1.8 * DT))
        longitudinal = float(action[1])
        drive = 9.0 * max(longitudinal, 0)
        brake = 16.0 * max(-longitudinal, 0)
        resistance = 0.35 + 0.0014 * self.speed**2
        self.speed = float(np.clip(self.speed + (drive - brake - resistance) * DT, 0, MAX_SPEED))
        requested_yaw = self.speed * math.tan(self.steering) / WHEELBASE
        yaw_limit = min(MAX_YAW_RATE, GRIP / max(self.speed, 1.0))
        desired_yaw = float(np.clip(requested_yaw, -yaw_limit, yaw_limit))
        self.yaw_rate += (desired_yaw - self.yaw_rate) * (1 - math.exp(-8 * DT))
        self.yaw_rate = float(np.clip(self.yaw_rate, -yaw_limit, yaw_limit))
        # Excess steering creates outward slip rather than unlimited cornering force.
        excess = float(np.clip((requested_yaw - desired_yaw) * self.speed, -2 * GRIP, 2 * GRIP))
        self.lateral_speed = (self.lateral_speed - excess * 0.15 * DT) * math.exp(-4 * DT)
        if self.speed < 0.03 and longitudinal <= 0:
            self.speed = self.lateral_speed = self.yaw_rate = 0.0
        self.heading = (self.heading + self.yaw_rate * DT + math.pi) % (2 * math.pi) - math.pi
        cosine, sine = math.cos(self.heading), math.sin(self.heading)
        self.x += (cosine * self.speed - sine * self.lateral_speed) * DT
        self.y += (sine * self.speed + cosine * self.lateral_speed) * DT
