"""Validated measurements passed from the policy/training runner to the viewer."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from flydriver.sensing import OBSERVATION_SIZE


@dataclass(frozen=True)
class NeuralTelemetry:
    """Final propagation-round activity in the identified graph's neuron order.

    Pass no snapshot to RaceView.draw for manual driving: activity and training values
    are then zero. Supplying a snapshot displays its measured values without running
    or training a controller inside the renderer.

    Optional diagnostics: per-neuron pre-tanh readout logit terms plus the zero-activity
    baseline (their sum reconstructs the action), per-sensor weighted encoder inputs,
    and final-round edge messages in adjacency.nonzero() order (post, pre). These are
    controller measurements, not inferred biological functions or action probabilities.
    """

    graph_id: str
    activity: np.ndarray
    mode: str = "policy"
    updates: int = 0
    reward: float = 0.0
    loss: float = 0.0
    round_activity: np.ndarray | None = None
    readout: np.ndarray | None = None
    readout_contributions: np.ndarray | None = None
    readout_baseline: np.ndarray | None = None
    sensory_drive: np.ndarray | None = None
    edge_messages: np.ndarray | None = None

    def __post_init__(self):
        values = np.array(self.activity, dtype=np.float32, copy=True)
        if values.ndim != 1 or not values.size or not np.isfinite(values).all():
            raise ValueError("Neural activity must be a nonempty finite vector")
        if np.any(np.abs(values) > 1):
            raise ValueError("Neural activity must be normalized to [-1, 1]")
        if not isinstance(self.graph_id, str) or not self.graph_id:
            raise ValueError("Neural telemetry requires a graph identity")
        if self.mode not in ("policy", "training", "probe"):
            raise ValueError("Neural telemetry mode must be policy, training, or probe")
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
        for name, shape in (("round_activity", (3, len(values))), ("readout", (2,))):
            source = getattr(self, name)
            if source is None:
                continue
            captured = np.array(source, dtype=np.float32, copy=True)
            if captured.shape != shape or not np.isfinite(captured).all():
                raise ValueError(f"{name} must be a finite array of shape {shape}")
            if np.any(np.abs(captured) > 1):
                raise ValueError(f"{name} must be normalized to [-1, 1]")
            if name == "round_activity" and not np.array_equal(captured[-1], values):
                raise ValueError("Final propagation round must equal displayed activity")
            captured.setflags(write=False)
            object.__setattr__(self, name, captured)
        if (self.readout_contributions is None) != (self.readout_baseline is None):
            raise ValueError("Readout contributions require their baseline")
        for name, shape in (
            ("readout_contributions", (len(values), 2)),
            ("readout_baseline", (2,)),
            ("sensory_drive", (len(values), OBSERVATION_SIZE)),
            ("edge_messages", None),
        ):
            source = getattr(self, name)
            if source is None:
                continue
            captured = np.array(source, dtype=np.float32, copy=True)
            wrong_shape = (
                captured.shape != shape
                if shape is not None
                else captured.ndim != 1 or not captured.size
            )
            if not np.isfinite(captured).all() or wrong_shape:
                raise ValueError(f"{name} requires finite values with the expected shape")
            captured.setflags(write=False)
            object.__setattr__(self, name, captured)
        if self.readout_contributions is not None:
            reconstructed = np.tanh(self.readout_baseline + self.readout_contributions.sum(axis=0))
            if self.readout is None or not np.allclose(
                reconstructed, self.readout, rtol=2e-5, atol=2e-5
            ):
                raise ValueError("Readout contributions and baseline must reconstruct the command")
