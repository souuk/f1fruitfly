"""Geometry-aware pure-pursuit teacher. Never called by a learned-policy rollout."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from flydriver.track import Track
from flydriver.vehicle import (
    GRIP,
    MAX_SPEED,
    WHEELBASE,
    Car,
    available_grip,
    drive_force,
    road_load,
    steering_limit,
)


@dataclass(frozen=True)
class TeacherConfig:
    max_speed: float = 24.0
    min_speed: float = 7.0
    grip_fraction: float = 0.6
    lookahead_seconds: float = 0.65
    braking_deceleration: float = 8.0

    def __post_init__(self):
        if not all(np.isfinite(value) and value > 0 for value in asdict(self).values()):
            raise ValueError("Teacher settings must be finite and positive")
        if (
            self.min_speed > self.max_speed
            or self.max_speed > MAX_SPEED
            or self.grip_fraction > 0.6
        ):
            raise ValueError("Teacher settings exceed the physical speed/grip envelope")


class TeacherDriver:
    def __init__(self, track: Track, config: TeacherConfig | None = None):
        self.track = track
        self.config = config or TeacherConfig()
        self.profile_distance = np.linspace(
            0, track.length, max(32, int(track.length / 3)), endpoint=False
        )
        self.speed_profile = self._speed_profile()

    def _speed_profile(self) -> np.ndarray:
        """Plan corner speeds and propagate braking requirements backwards around the lap."""
        before = self.track.sample(self.profile_distance - 6)[1]
        after = self.track.sample(self.profile_distance + 6)[1]
        curvature = abs((after - before + np.pi) % (2 * np.pi) - np.pi) / 12
        speeds = np.linspace(self.config.min_speed, self.config.max_speed, 512)
        load = speeds**2 / np.array([available_grip(float(speed)) for speed in speeds])
        limits = np.interp(self.config.grip_fraction / np.maximum(curvature, 1e-8), load, speeds)
        spacing = self.track.length / len(limits)
        for _ in range(2):
            for index in range(len(limits) - 1, -1, -1):
                limits[index] = min(
                    limits[index],
                    math.sqrt(
                        limits[(index + 1) % len(limits)] ** 2
                        + 2 * self.config.braking_deceleration * spacing
                    ),
                )
        return limits

    def target_speed(self, route: float, speed: float) -> float:
        if self.config.max_speed <= 24:
            headings = self.track.sample(route + np.arange(5, 65, 5))[1]
            curvature = max(abs(np.diff(np.unwrap(headings))) / 5)
            return float(
                np.clip(
                    math.sqrt(self.config.grip_fraction * GRIP / max(curvature, 0.002)),
                    self.config.min_speed,
                    self.config.max_speed,
                )
            )
        return float(
            np.interp(
                (route + max(6, speed * 0.25)) % self.track.length,
                self.profile_distance,
                self.speed_profile,
                period=self.track.length,
            )
        )

    def action(self, car: Car) -> np.ndarray:
        route = float(self.track.project(car.position)[0])
        lookahead = max(9.0, self.config.lookahead_seconds * car.speed)
        target = self.track.sample(route + lookahead)[0]
        delta = target - car.position
        angle = math.atan2(delta[1], delta[0]) - car.heading
        steering = math.atan2(2 * WHEELBASE * math.sin(angle), lookahead) / steering_limit(
            car.speed
        )
        target_speed = self.target_speed(route, car.speed)
        pedal = (target_speed - car.speed) * 0.65
        if self.config.max_speed > 24:
            pedal = (
                road_load(car.speed) / drive_force(car.speed) + (target_speed - car.speed) * 0.35
            )
        return np.clip([steering, pedal], -1, 1).astype(np.float32)
