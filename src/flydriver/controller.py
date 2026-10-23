"""A stateless controller preserving fly connectivity, with optional positive edge gains."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from flydriver.graph import FlyGraph
from flydriver.sensing import OBSERVATION_SCHEMA
from flydriver.sensing import OBSERVATION_SIZE as OBSERVATION_SIZE
from flydriver.storage import atomic_replace

ACTION_SIZE = 2
PROPAGATION_STEPS = 3
CHECKPOINT_VERSION = 2


class FlyController(nn.Module):
    """Artificial sensors -> encoder -> three fly-graph rounds -> driving actions.

    Graph edges and signs are fixed. Optional learned positive gains alter existing
    strengths only, with incoming magnitudes renormalized after applying the gains. The graph
    has no persistent state: each decision starts with the current observation.
    This deliberately avoids needing a recurrent PPO rollout implementation.
    """

    def __init__(
        self, graph: FlyGraph, *, learn_edge_gains: bool = False, readout_hidden: int = 0
    ) -> None:
        super().__init__()
        self.graph_id = graph.graph_id
        self.training_metadata: dict = {}
        self.encoder = nn.Linear(OBSERVATION_SIZE, graph.node_count)
        if type(readout_hidden) is not int or not 0 <= readout_hidden <= 128:
            raise ValueError("Controller readout architecture requires 0 to 128 hidden units")
        self.readout_hidden = readout_hidden
        self.readout = (
            nn.Sequential(
                nn.Linear(graph.node_count, readout_hidden),
                nn.Tanh(),
                nn.Linear(readout_hidden, ACTION_SIZE),
            )
            if readout_hidden
            else nn.Linear(graph.node_count, ACTION_SIZE)
        )
        self.register_buffer("adjacency", torch.from_numpy(graph.adjacency()))
        self.connectivity_mode = "positive_edge_gains" if learn_edge_gains else "fixed"
        rows, columns = self.adjacency.nonzero(as_tuple=True)
        self.register_buffer("edge_rows", rows, persistent=False)
        self.register_buffer("edge_columns", columns, persistent=False)
        self.register_parameter(
            "edge_log_gain", nn.Parameter(torch.zeros(len(rows))) if learn_edge_gains else None
        )
        self._inference_connectivity = None

    def effective_adjacency(self) -> torch.Tensor:
        if self.edge_log_gain is None:
            return self.adjacency
        matrix = self.adjacency.clone()
        matrix[self.edge_rows, self.edge_columns] *= self.edge_log_gain.clamp(-2, 2).exp()
        return matrix / matrix.abs().sum(dim=1, keepdim=True).clamp_min(1e-12)

    def _propagation_adjacency(self) -> torch.Tensor:
        if self.edge_log_gain is None or self.training or torch.is_grad_enabled():
            return self.effective_adjacency()
        tensors = (self.adjacency, self.edge_log_gain, self.edge_rows, self.edge_columns)
        # Inference tensors have no mutation counter. Keep their ordinary computation
        # rather than assume they cannot be edited by an inference-mode caller.
        if any(tensor.is_inference() for tensor in tensors):
            return self.effective_adjacency()
        signature = tuple(
            (id(tensor), tensor._version, tensor.data_ptr(), tensor.device, tensor.dtype)
            for tensor in tensors
        )
        if self._inference_connectivity is None or self._inference_connectivity[0] != signature:
            self._inference_connectivity = (signature, self.effective_adjacency())
        return self._inference_connectivity[1]

    def _propagate(self, observations: torch.Tensor, *, capture: bool = False):
        if observations.ndim < 1 or observations.shape[-1] != OBSERVATION_SIZE:
            raise ValueError(f"Expected observations with final dimension {OBSERVATION_SIZE}")
        if not torch.is_floating_point(observations) or not torch.isfinite(observations).all():
            raise ValueError("Observations must be finite floating-point values")
        activity = torch.tanh(self.encoder(observations))
        adjacency = self._propagation_adjacency()
        history = []
        for _ in range(PROPAGATION_STEPS):
            activity = torch.tanh(nn.functional.linear(activity, adjacency))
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
                "checkpoint_version": 4
                if self.readout_hidden
                else (3 if self.edge_log_gain is not None else CHECKPOINT_VERSION),
                "connectivity_mode": self.connectivity_mode,
                "readout_hidden": self.readout_hidden,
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
        atomic_replace(temporary, path)

    @classmethod
    def load(cls, path: Path, graph: FlyGraph) -> FlyController:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict):
            raise ValueError("Controller checkpoint must contain a metadata and state dictionary")
        mode = checkpoint.get("connectivity_mode", "fixed")
        if mode not in ("fixed", "positive_edge_gains"):
            raise ValueError("Unsupported controller connectivity mode")
        hidden = checkpoint.get("readout_hidden", 0)
        if type(hidden) is not int or not 0 <= hidden <= 128:
            raise ValueError("Controller checkpoint has incompatible readout architecture")
        expected = {
            "checkpoint_version": 4
            if hidden
            else (3 if mode == "positive_edge_gains" else CHECKPOINT_VERSION),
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
        controller = cls(
            graph, learn_edge_gains=mode == "positive_edge_gains", readout_hidden=hidden
        )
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
