"""Offline anatomical coordinates and camera geometry for the live controller map."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from flydriver.graph import FlyGraph

ATLAS_PATH = Path(__file__).parent / "assets" / "flywire783-atlas.json"


@dataclass(frozen=True)
class BrainAtlas:
    neurons: tuple[dict, ...]
    positions: np.ndarray
    context: np.ndarray


def load_atlas(graph: FlyGraph, path: Path = ATLAS_PATH) -> BrainAtlas:
    artifact = json.loads(path.read_text(encoding="utf-8"))
    payload = {key: artifact[key] for key in ("neurons", "context_somata_um")}
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if artifact.get("version") != 1 or artifact.get("payload_sha256") != digest:
        raise ValueError("Brain atlas integrity check failed")
    if artifact.get("graph_id") != graph.graph_id or [
        cell["id"] for cell in payload["neurons"]
    ] != list(map(str, graph.neuron_ids)):
        raise ValueError("Brain atlas must match the controller graph and neuron order")
    positions = np.asarray([cell["position_um"] for cell in payload["neurons"]], dtype=float)
    context = np.asarray(payload["context_somata_um"], dtype=float)
    if positions.shape != (graph.node_count, 3) or (
        context.ndim != 2 or context.shape[1] != 3 or len(context) < 2
    ):
        raise ValueError("Brain atlas requires 3D neuron and context positions")
    if not np.isfinite(positions).all() or not np.isfinite(context).all():
        raise ValueError("Brain atlas positions must be finite")
    positions.setflags(write=False)
    context.setflags(write=False)
    return BrainAtlas(tuple(payload["neurons"]), positions, context)


def project_brain(points, center, yaw, pitch):
    """Rotate anatomical micrometers into camera x/y/depth without altering distances."""
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    rotation = np.array([[cy, 0, sy], [sp * sy, cp, -sp * cy], [-cp * sy, sp, cp * cy]])
    return (np.asarray(points) - center) @ rotation.T
