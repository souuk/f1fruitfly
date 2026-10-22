"""Validated snapshots supplied by a future policy/training runner to the viewer."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np


@dataclass(frozen=True)
class NeuralTelemetry:
    """Final propagation-round activity in the identified graph's neuron order.

    Pass no snapshot to RaceView.draw for manual driving: activity and training values
    are then zero. Supplying a snapshot displays its measured values without running
    or training a controller inside the renderer.
    """

    graph_id: str
    activity: np.ndarray
    mode: str = "policy"
    updates: int = 0
    reward: float = 0.0
    loss: float = 0.0

    def __post_init__(self):
        values = np.array(self.activity, dtype=np.float32, copy=True)
        if values.ndim != 1 or not values.size or not np.isfinite(values).all():
            raise ValueError("Neural activity must be a nonempty finite vector")
        if np.any(np.abs(values) > 1):
            raise ValueError("Neural activity must be normalized to [-1, 1]")
        if not isinstance(self.graph_id, str) or not self.graph_id:
            raise ValueError("Neural telemetry requires a graph identity")
        if self.mode not in ("policy", "training"):
            raise ValueError("Neural telemetry mode must be policy or training")
        if (
            isinstance(self.updates, bool)
            or not isinstance(self.updates, Integral)
            or self.updates < 0
        ):
            raise ValueError("Training updates must be a nonnegative integer")
        if not np.isfinite([self.reward, self.loss]).all() or self.loss < 0:
            raise ValueError("Training reward/loss must be finite, with nonnegative loss")
        values.setflags(write=False)
        object.__setattr__(self, "activity", values)
