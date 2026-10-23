"""Training-only section curriculum; the ordinary driving/evaluation env stays unchanged."""

from __future__ import annotations

import signal
from dataclasses import asdict, dataclass

import gymnasium as gym
import numpy as np
import torch

from flydriver.environment import DrivingEnv
from flydriver.laps import LapTracker
from flydriver.track import SHANGHAI_TRACK_ID
from flydriver.vehicle import ACTION_HZ, PHYSICS_HZ, Car


@dataclass(frozen=True)
class Lesson:
    distance_m: float
    speed_limit_mps: float
    seconds: float


LESSONS = (
    Lesson(180, 22, 35),
    Lesson(450, 38, 55),
    Lesson(1200, 60, 90),
    Lesson(5451, 0, 600),
)


class CurriculumEnv(gym.Wrapper):
    def __init__(self, stage=0, seed=7):
        if type(stage) is not int or not 0 <= stage < len(LESSONS):
            raise ValueError("Invalid curriculum stage")
        super().__init__(DrivingEnv(max_seconds=LESSONS[stage].seconds))
        self.stage = stage
        self.rng = np.random.default_rng(seed)
        self.episode_return = 0.0
        self.episode_steps = self.stalled_steps = self.cap_interventions = 0
        self.reward_high_water = 0.0
        self.reward_checkpoints = 0

    def set_stage(self, stage):
        if type(stage) is not int or not 0 <= stage < len(LESSONS):
            raise ValueError("Invalid curriculum stage")
        self.stage = stage
        self.env.max_ticks = round(LESSONS[stage].seconds * PHYSICS_HZ)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if options is None:
            options = (
                {}
                if self.stage == len(LESSONS) - 1
                else {
                    "start_gate": int(self.rng.integers(0, 32)),
                    "speed": float(self.rng.uniform(5, 10)),
                    "lateral_offset": float(self.rng.uniform(-0.6, 0.6)),
                    "heading_offset": float(self.rng.uniform(-0.025, 0.025)),
                }
            )
        observation, info = self.env.reset(seed=seed, options=options)
        self.episode_return = self.reward_high_water = 0.0
        self.episode_steps = self.stalled_steps = self.cap_interventions = 0
        self.reward_checkpoints = 0
        return observation, {**info, "curriculum_stage": self.stage}

    def _progress_reward(self):
        """Pay only valid new high water and ordered checkpoints, never repeated motion."""
        tracker = self.env.tracker
        distance = tracker.high_water * self.env.track.length
        gained = max(0.0, distance - self.reward_high_water) if tracker.valid else 0.0
        checkpoints = max(0, tracker.passed - self.reward_checkpoints) if tracker.valid else 0
        self.reward_high_water = max(self.reward_high_water, distance)
        self.reward_checkpoints = max(self.reward_checkpoints, tracker.passed)
        return gained / 10 + checkpoints * 0.5, gained

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError("Action must contain two finite steering/throttle values")
        applied = np.clip(action, -1, 1).copy()
        limit = LESSONS[self.stage].speed_limit_mps
        if limit and self.env.car.speed >= limit:
            applied[1] = -1.0
            self.cap_interventions += 1
        observation, _, terminated, truncated, info = self.env.step(applied)
        reward, gained = self._progress_reward()
        reward -= 0.02 / ACTION_HZ
        self.stalled_steps = 0 if gained > 0.01 else self.stalled_steps + 1
        success = self.env.tracker.valid and (
            self.env.tracker.complete
            or (
                self.stage < len(LESSONS) - 1
                and self.reward_high_water >= LESSONS[self.stage].distance_m
            )
        )
        if not self.env.tracker.valid:
            reward -= 10
        elif self.env.tracker.complete:
            reward += 50
        elif success:
            reward += 5
            terminated, truncated = True, False
        elif self.stalled_steps >= ACTION_HZ * 10:
            truncated = True
            info["termination_reason"] = "training_stall"
        if truncated:
            reward -= 2
        self.env.done = bool(terminated or truncated)
        self.episode_return += reward
        self.episode_steps += 1
        info.update(
            curriculum_stage=self.stage,
            section_success=bool(success),
            training_speed_limit_mps=limit,
            cap_interventions=self.cap_interventions,
            reward_distance_m=self.reward_high_water,
        )
        if self.env.done:
            info["episode"] = {
                "r": float(self.episode_return),
                "l": self.episode_steps,
                "t": self.env.simulation_time,
            }
            info["is_success"] = bool(success)
        return observation, float(reward), bool(terminated), bool(truncated), info

    def snapshot(self):
        tracker = {
            key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in vars(self.env.tracker).items()
            if key != "track"
        }
        return {
            "track_id": self.env.track_id,
            "stage": self.stage,
            "rng": self.rng.bit_generator.state,
            "env_rng": self.env.np_random.bit_generator.state,
            "car": asdict(self.env.car),
            "tracker": tracker,
            "ticks": self.env.ticks,
            "done": self.env.done,
            "action": self.env.action.tolist(),
            "reward_high_water": self.reward_high_water,
            "reward_checkpoints": self.reward_checkpoints,
            "episode_return": self.episode_return,
            "episode_steps": self.episode_steps,
            "stalled_steps": self.stalled_steps,
            "cap_interventions": self.cap_interventions,
        }

    def restore(self, state):
        if state["track_id"] != SHANGHAI_TRACK_ID:
            raise ValueError("Training state requires updated Shanghai")
        self.set_stage(state["stage"])
        self.rng.bit_generator.state = state["rng"]
        self.env.np_random.bit_generator.state = state["env_rng"]
        self.env.car = Car(**state["car"])
        self.env.tracker = LapTracker(self.env.track)
        for key, value in state["tracker"].items():
            setattr(
                self.env.tracker,
                key,
                np.asarray(value) if key == "last_position" and value is not None else value,
            )
        self.env.ticks, self.env.done = state["ticks"], state["done"]
        self.env.action = np.asarray(state["action"])
        for name in (
            "reward_high_water",
            "reward_checkpoints",
            "episode_return",
            "episode_steps",
            "stalled_steps",
            "cap_interventions",
        ):
            setattr(self, name, state[name])
        return self.env._observation()


@dataclass(frozen=True)
class WorkerFactory:
    stage: int
    seed: int
    subprocess: bool = True

    def __call__(self):
        torch.set_num_threads(1)
        if self.subprocess:
            # The coordinator saves cooperatively; a console Ctrl+C must not kill workers.
            signal.signal(signal.SIGINT, signal.SIG_IGN)
        return CurriculumEnv(self.stage, self.seed)
