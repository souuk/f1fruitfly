"""Headless-by-default Gymnasium driving environment, independent of wall-clock time."""

from __future__ import annotations

import hashlib

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from flydriver.laps import LapTracker
from flydriver.sensing import OBSERVATION_NAMES as OBSERVATION_NAMES
from flydriver.sensing import OBSERVATION_SIZE, RAY_ANGLES
from flydriver.track import CHECKPOINT_COUNT, RAY_RANGE, Track
from flydriver.vehicle import (
    ACTION_HZ,
    MAX_LATERAL_SPEED,
    MAX_SPEED,
    MAX_YAW_RATE,
    PHYSICS_HZ,
    SUBSTEPS,
    Car,
)


class DrivingEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(
        self,
        *,
        track: Track | None = None,
        render_mode: str | None = None,
        max_seconds: float = 600,
    ):
        if render_mode not in (None, "human", "rgb_array"):
            raise ValueError("Unsupported render mode")
        if not np.isfinite(max_seconds) or max_seconds <= 0:
            raise ValueError("Episode duration must be finite and positive")
        self.track = track if track is not None else Track.shanghai()
        self.track_id = hashlib.sha256(self.track.identity_bytes()).hexdigest()
        self.render_mode = render_mode
        self.max_ticks = int(max_seconds * PHYSICS_HZ)
        self.action_space = spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
        self.observation_space = spaces.Box(
            np.array([0.0] * (len(RAY_ANGLES) + 1) + [-1.0] * 2, dtype=np.float32),
            np.ones(OBSERVATION_SIZE, dtype=np.float32),
            dtype=np.float32,
        )
        self.car: Car | None = None
        self.ticks = 0
        self.tracker = LapTracker(self.track)
        self.done = False
        self.action = np.zeros(2)
        self.rays = np.zeros(len(RAY_ANGLES))
        self._view = None

    @property
    def simulation_time(self) -> float:
        return self.ticks / PHYSICS_HZ

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = dict(options or {})
        if options.keys() - {"start_gate", "lateral_offset", "heading_offset", "speed"}:
            raise ValueError("Unknown start condition")
        start_gate = options.get("start_gate", 0)
        if type(start_gate) is not int or not 0 <= start_gate < CHECKPOINT_COUNT:
            raise ValueError("start_gate must be an integer in [0, 32)")
        lateral, angle, speed = (
            options.get("lateral_offset", 0.0),
            options.get("heading_offset", 0.0),
            options.get("speed", 0.0),
        )
        start_route = start_gate * self.track.length / CHECKPOINT_COUNT - 8
        lateral_bound = min(self.track.width / 4, float(self.track.width_at(start_route).min()) - 2)
        if not np.isfinite([lateral, angle, speed]).all() or not (
            abs(lateral) <= lateral_bound and abs(angle) <= 0.3 and 0 <= speed <= MAX_SPEED
        ):
            raise ValueError("Start conditions exceed safe finite perturbation bounds")
        position, heading = self.track.sample(start_route)
        position = position + lateral * np.array([-np.sin(heading), np.cos(heading)])
        self.car = Car(float(position[0]), float(position[1]), float(heading + angle), float(speed))
        if not self.track.contains_car(self.car.corners()):
            raise ValueError("Start condition places the car outside the road")
        self.ticks, self.done = 0, False
        self.tracker = LapTracker(self.track, start_gate=start_gate)
        self.action = np.zeros(2)
        return self._observation(), self._info()

    def _observation(self) -> np.ndarray:
        self.rays = self.track.raycast(self.car.position, self.car.heading)
        observation = np.concatenate(
            (
                self.rays / RAY_RANGE,
                [
                    self.car.speed / MAX_SPEED,
                    self.car.lateral_speed / MAX_LATERAL_SPEED,
                    self.car.yaw_rate / MAX_YAW_RATE,
                ],
            )
        )
        return np.clip(observation, self.observation_space.low, self.observation_space.high).astype(
            np.float32
        )

    def _info(self) -> dict:
        _, offset, _ = self.track.project(self.car.position)
        return {
            "track_id": self.track_id,
            "simulation_time": self.simulation_time,
            "lap_time": self.tracker.lap_time,
            "elapsed_lap_time": self.tracker.elapsed(self.simulation_time),
            "lap_started": self.tracker.started,
            "lap_complete": self.tracker.complete,
            "lap_valid": self.tracker.valid,
            "termination_reason": self.tracker.reason,
            "progress": self.tracker.progress,
            "checkpoints_passed": self.tracker.passed,
            "next_checkpoint": self.tracker.next_gate,
            "speed_mps": self.car.speed,
            "lateral_offset_m": float(offset),
        }

    def step(self, action):
        if self.car is None or self.done:
            raise RuntimeError("Call reset before stepping a new or completed episode")
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError("Action must contain two finite steering/throttle values")
        self.action = np.clip(action, -1, 1)
        reward = -0.01 / ACTION_HZ
        for _ in range(SUBSTEPS):
            old = self.car.position
            self.car.advance(self.action)
            self.ticks += 1
            if not self.track.contains_car(self.car.corners()):
                self.tracker.invalidate("off_track")
            route, _, _ = self.track.project(self.car.position)
            gained = self.tracker.update(old, self.car.position, self.simulation_time, float(route))
            reward += gained * self.track.length / 100
            if not self.tracker.valid or self.tracker.complete or self.ticks >= self.max_ticks:
                break
        terminated = not self.tracker.valid or self.tracker.complete
        truncated = self.ticks >= self.max_ticks and not terminated
        if terminated:
            reward += 10 if self.tracker.complete else -5
        if truncated:
            self.tracker.reason = "time_limit"
        self.done = bool(terminated or truncated)
        return self._observation(), float(reward), bool(terminated), bool(truncated), self._info()

    def render(self):
        if self.render_mode is None:
            return None
        if self.car is None:
            raise RuntimeError("Call reset before rendering")
        if self._view is None:
            from flydriver.viewer import RaceView

            self._view = RaceView(headless=self.render_mode == "rgb_array")
        self._view.draw(self)
        return self._view.pixels() if self.render_mode == "rgb_array" else self._view.present()

    def close(self):
        if self._view is not None:
            self._view.close()
            self._view = None
