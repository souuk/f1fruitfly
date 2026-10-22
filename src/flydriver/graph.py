"""Portable, content-addressed fly graph artifacts with no dataframe dependency."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ARTIFACT_VERSION = 1
ARRAY_NAMES = ("neuron_ids", "source_indices", "pre", "post", "weights", "synapse_counts")
DEFAULT_GRAPH_PATH = Path(__file__).parent / "assets" / "flywire783-256.npz"


def _identity(arrays: dict[str, np.ndarray], provenance: dict) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps(provenance, sort_keys=True, separators=(",", ":")).encode())
    for name in ARRAY_NAMES:
        # Canonical little-endian int64 avoids platform and integer-width differences.
        array = np.ascontiguousarray(arrays[name], dtype="<i8")
        digest.update(name.encode() + b"\0")
        digest.update(json.dumps(array.shape).encode() + b"\0")
        digest.update(array.tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class FlyGraph:
    neuron_ids: np.ndarray
    source_indices: np.ndarray
    pre: np.ndarray
    post: np.ndarray
    weights: np.ndarray
    synapse_counts: np.ndarray
    provenance: dict

    def __post_init__(self) -> None:
        for name in ARRAY_NAMES:
            value = np.asarray(getattr(self, name))
            if value.ndim != 1 or value.dtype.kind not in "iu":
                raise ValueError(f"{name} must be a one-dimensional integer array")
            value = value.astype(np.int64, copy=True)
            value.flags.writeable = False
            object.__setattr__(self, name, value)
        n = len(self.neuron_ids)
        if n < 2 or len(self.source_indices) != n:
            raise ValueError("A graph requires at least two neurons and matching source indices")
        if len(np.unique(self.neuron_ids)) != n or len(np.unique(self.source_indices)) != n:
            raise ValueError("Neuron IDs and source indices must be unique")
        if (self.neuron_ids < 0).any() or (self.source_indices < 0).any():
            raise ValueError("Neuron IDs and source indices must be nonnegative")
        edges = len(self.pre)
        if not edges or any(len(getattr(self, k)) != edges for k in ARRAY_NAMES[3:]):
            raise ValueError("Edge arrays must be nonempty and have matching lengths")
        if min(self.pre.min(), self.post.min()) < 0 or max(self.pre.max(), self.post.max()) >= n:
            raise ValueError("An edge endpoint is outside the selected graph")
        if (self.synapse_counts <= 0).any() or (abs(self.weights) > self.synapse_counts).any():
            raise ValueError("Invalid signed connection strength or synapse count")
        if not self.weights.any():
            raise ValueError("A graph requires at least one nonzero connection")
        # Make artifact identity independent of external mutations of the provided dict.
        object.__setattr__(self, "provenance", json.loads(json.dumps(self.provenance)))

    @property
    def node_count(self) -> int:
        return len(self.neuron_ids)

    @property
    def graph_id(self) -> str:
        arrays = {name: getattr(self, name) for name in ARRAY_NAMES}
        return _identity(arrays, self.provenance)

    def adjacency(self) -> np.ndarray:
        """A[post, pre], normalized by the sum of absolute incoming weights."""
        matrix = np.zeros((self.node_count, self.node_count), dtype=np.float64)
        np.add.at(matrix, (self.post, self.pre), self.weights)
        denominator = np.abs(matrix).sum(axis=1, keepdims=True)
        matrix /= np.maximum(denominator, 1)
        return matrix.astype(np.float32)

    def summary(self) -> dict:
        return {
            "graph_id": self.graph_id,
            "neurons": self.node_count,
            "directed_edges": len(self.pre),
            "synapses": int(self.synapse_counts.sum()),
            "positive_edges": int((self.weights > 0).sum()),
            "negative_edges": int((self.weights < 0).sum()),
            "zero_weight_edges": int((self.weights == 0).sum()),
        }


def save_graph(graph: FlyGraph, path: Path) -> None:
    if path.suffix != ".npz":
        raise ValueError("Graph output must use the .npz extension")
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {name: getattr(graph, name) for name in ARRAY_NAMES}
    np.savez_compressed(path, **arrays)
    manifest = {
        "artifact_version": ARTIFACT_VERSION,
        **graph.summary(),
        "provenance": graph.provenance,
    }
    path.with_suffix(".json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def load_graph(path: Path = DEFAULT_GRAPH_PATH) -> FlyGraph:
    manifest = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if manifest.get("artifact_version") != ARTIFACT_VERSION:
        raise ValueError("Unsupported graph artifact version; regenerate using prepare-data")
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(ARRAY_NAMES):
            raise ValueError("Graph artifact has unexpected or missing arrays")
        graph = FlyGraph(
            **{name: archive[name] for name in ARRAY_NAMES}, provenance=manifest["provenance"]
        )
    if any(manifest.get(key) != value for key, value in graph.summary().items()):
        raise ValueError("Graph artifact identity or summary does not match its manifest")
    return graph
