"""Ordered, directional gate crossings and simulation-time lap timing."""

from __future__ import annotations

import numpy as np

from flydriver.track import CHECKPOINT_COUNT, Track, cross
from flydriver.vehicle import DT, MAX_LATERAL_SPEED, MAX_SPEED


class LapTracker:
    def __init__(self, track: Track, start_gate: int = 0):
        self.track = track
        self.started = False
        self.complete = False
        self.valid = True
        self.reason = ""
        self.start_gate = start_gate
        self.next_gate = start_gate
        self.passed = 0
        self.start_time: float | None = None
        self.lap_time: float | None = None
        self.progress = 0.0
        self.high_water = 0.0
        self.last_position: np.ndarray | None = None

    def invalidate(self, reason: str) -> None:
        self.valid, self.reason = False, reason

    def update(self, old: np.ndarray, new: np.ndarray, time: float, route: float) -> float:
        if not self.valid or self.complete:
            return 0.0
        if self.last_position is not None and np.linalg.norm(old - self.last_position) > 1e-6:
            self.invalidate("discontinuous_motion")
            return 0.0
        self.last_position = new.copy()
        if np.linalg.norm(new - old) > (MAX_SPEED + MAX_LATERAL_SPEED) * DT + 0.1:
            self.invalidate("discontinuous_motion")
            return 0.0
        tangents, centers = self.track.gate_tangents, self.track.gate_positions
        old_side = np.sum((old - centers) * tangents, axis=1)
        new_side = np.sum((new - centers) * tangents, axis=1)
        crossings = ((old_side <= 0) & (new_side > 0)) | ((old_side >= 0) & (new_side < 0))
        for gate in np.flatnonzero(crossings):
            fraction = old_side[gate] / (old_side[gate] - new_side[gate])
            point = old + fraction * (new - old)
            offset = cross(tangents[gate], point - centers[gate])
            right, left = self.track.width_at(gate * self.track.length / CHECKPOINT_COUNT)
            if not -right <= offset <= left:
                continue
            if new_side[gate] < old_side[gate]:
                self.invalidate("wrong_direction")
                return 0.0
            if gate != self.next_gate:
                self.invalidate("missed_checkpoint")
                return 0.0
            crossing_time = time - DT + fraction * DT
            if not self.started:
                self.started, self.start_time = True, crossing_time
                self.next_gate = (self.start_gate + 1) % CHECKPOINT_COUNT
            elif gate == self.start_gate:
                self.complete, self.lap_time = True, crossing_time - self.start_time
                self.passed, self.progress = CHECKPOINT_COUNT, 1.0
            else:
                self.passed += 1
                self.next_gate = (self.next_gate + 1) % CHECKPOINT_COUNT
        if self.started and not self.complete:
            spacing = self.track.length / CHECKPOINT_COUNT
            previous_gate = self.passed * spacing
            relative_route = (route - self.start_gate * spacing) % self.track.length
            fraction = np.clip((relative_route - previous_gate) / spacing, 0, 1)
            self.progress = float((self.passed + fraction) / CHECKPOINT_COUNT)
        gained = max(0.0, self.progress - self.high_water)
        self.high_water = max(self.high_water, self.progress)
        return gained

    def elapsed(self, time: float) -> float:
        if self.lap_time is not None:
            return self.lap_time
        return max(0.0, time - self.start_time) if self.start_time is not None else 0.0
