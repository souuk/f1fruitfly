"""Geometry-aware pure-pursuit teacher. Never called by a learned-policy rollout."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from flydriver.track import Track
from flydriver.vehicle import GRIP, WHEELBASE, Car, steering_limit


@dataclass(frozen=True)
class TeacherConfig:
    max_speed: float = 24.0
    min_speed: float = 7.0
    grip_fraction: float = 0.6
    lookahead_seconds: float = 0.65

    def __post_init__(self):
        if not all(np.isfinite(value) and value > 0 for value in asdict(self).values()):
            raise ValueError("Teacher settings must be finite and positive")
        if self.min_speed > self.max_speed or self.max_speed > 24 or self.grip_fraction > 0.6:
            raise ValueError("Teacher settings exceed the validated conservative envelope")


class TeacherDriver:
    def __init__(self, track: Track, config: TeacherConfig | None = None):
        self.track = track
        self.config = config or TeacherConfig()

    def action(self, car: Car) -> np.ndarray:
        route = float(self.track.project(car.position)[0])
        lookahead = max(9.0, self.config.lookahead_seconds * car.speed)
        target = self.track.sample(route + lookahead)[0]
        delta = target - car.position
        angle = math.atan2(delta[1], delta[0]) - car.heading
        steering = math.atan2(2 * WHEELBASE * math.sin(angle), lookahead) / steering_limit(
            car.speed
        )
        headings = self.track.sample(route + np.arange(5, 65, 5))[1]
        curvature = max(abs(np.diff(np.unwrap(headings))) / 5)
        target_speed = np.clip(
            math.sqrt(self.config.grip_fraction * GRIP / max(curvature, 0.002)),
            self.config.min_speed,
            self.config.max_speed,
        )
        return np.clip([steering, (target_speed - car.speed) * 0.65], -1, 1).astype(np.float32)
