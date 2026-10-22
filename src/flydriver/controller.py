"""A stateless, differentiable controller with fixed signed fly-connectome wiring."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from flydriver.graph import FlyGraph
from flydriver.sensing import OBSERVATION_SCHEMA
from flydriver.sensing import OBSERVATION_SIZE as OBSERVATION_SIZE

ACTION_SIZE = 2
PROPAGATION_STEPS = 3
CHECKPOINT_VERSION = 2


class FlyController(nn.Module):
    """Artificial sensors -> encoder -> three fly-graph rounds -> driving actions.

    Graph edges and signs are fixed buffers, not trainable parameters. The graph
    has no persistent state: each decision starts with the current observation.
    This deliberately avoids needing a recurrent PPO rollout implementation.
    """

    def __init__(self, graph: FlyGraph) -> None:
        super().__init__()
        self.graph_id = graph.graph_id
        self.training_metadata: dict = {}
        self.encoder = nn.Linear(OBSERVATION_SIZE, graph.node_count)
        self.readout = nn.Linear(graph.node_count, ACTION_SIZE)
        self.register_buffer("adjacency", torch.from_numpy(graph.adjacency()))

    def _propagate(self, observations: torch.Tensor, *, capture: bool = False):
        if observations.ndim < 1 or observations.shape[-1] != OBSERVATION_SIZE:
            raise ValueError(f"Expected observations with final dimension {OBSERVATION_SIZE}")
        if not torch.is_floating_point(observations) or not torch.isfinite(observations).all():
            raise ValueError("Observations must be finite floating-point values")
        activity = torch.tanh(self.encoder(observations))
        history = []
        for _ in range(PROPAGATION_STEPS):
            activity = torch.tanh(nn.functional.linear(activity, self.adjacency))
            if capture:
                history.append(activity)
        return activity, history

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        activity, _ = self._propagate(observations)
        # action[0] = steering, action[1] = signed throttle/brake, both in [-1, 1].
        return torch.tanh(self.readout(activity))

    def forward_with_activity(
        self, observations: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        activity, history = self._propagate(observations, capture=True)
        return torch.tanh(self.readout(activity)), torch.stack(history, dim=-2)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        torch.save(
            {
                "checkpoint_version": CHECKPOINT_VERSION,
                "graph_id": self.graph_id,
                "observation_size": OBSERVATION_SIZE,
                "observation_schema": OBSERVATION_SCHEMA,
                "action_size": ACTION_SIZE,
                "propagation_steps": PROPAGATION_STEPS,
                "state_dict": self.state_dict(),
                "training_metadata": self.training_metadata,
            },
            temporary,
        )
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path, graph: FlyGraph) -> FlyController:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict):
            raise ValueError("Controller checkpoint must contain a metadata and state dictionary")
        expected = {
            "checkpoint_version": CHECKPOINT_VERSION,
            "graph_id": graph.graph_id,
            "observation_size": OBSERVATION_SIZE,
            "observation_schema": OBSERVATION_SCHEMA,
            "action_size": ACTION_SIZE,
            "propagation_steps": PROPAGATION_STEPS,
        }
        if any(checkpoint.get(key) != value for key, value in expected.items()):
            raise ValueError(
                "Controller checkpoint has incompatible graph or architecture metadata"
            )
        controller = cls(graph)
        state = checkpoint.get("state_dict")
        if not isinstance(state, dict):
            raise ValueError("Controller checkpoint requires a state dictionary")
        stored_adjacency = state.get("adjacency")
        if not isinstance(stored_adjacency, torch.Tensor) or not torch.equal(
            stored_adjacency, controller.adjacency
        ):
            raise ValueError("Checkpoint's connectivity differs from the identified graph")
        expected_state = controller.state_dict()
        if state.keys() != expected_state.keys():
            raise ValueError("Controller checkpoint state has unexpected or missing tensors")
        for name, tensor in state.items():
            expected_tensor = expected_state[name]
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.shape != expected_tensor.shape
                or tensor.dtype != expected_tensor.dtype
                or not torch.isfinite(tensor).all()
            ):
                raise ValueError(
                    f"Controller checkpoint state '{name}' must be a finite tensor "
                    "with the expected shape and dtype"
                )
        controller.load_state_dict(state, strict=True)
        metadata = checkpoint.get("training_metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError("Controller training metadata must be a dictionary")
        controller.training_metadata = metadata
        return controller
