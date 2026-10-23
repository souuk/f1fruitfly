"""Offline sensor-encoder corrections compiled into the existing fly architecture."""

from __future__ import annotations

import json
import math
from copy import deepcopy

import torch
from torch import nn

from flydriver.controller import PROPAGATION_STEPS
from flydriver.readout_refinement import mixed_logit_delta
from flydriver.sensing import OBSERVATION_SIZE
from flydriver.track import SHANGHAI_TRACK_ID


def load_corrections(path, graph, *, parent_sha256=None):
    """Validate the separate teacher-correction/anchor archive schema."""
    import numpy as np

    try:
        with np.load(path, allow_pickle=False) as data:
            observations, targets, anchors = (
                data[k].copy() for k in ("observations", "targets", "anchors")
            )
            metadata = json.loads(str(data["metadata"].item()))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Corrections require numeric arrays and JSON metadata") from error
    if (
        not isinstance(metadata, dict)
        or metadata.get("track_id") != SHANGHAI_TRACK_ID
        or metadata.get("graph_id") != graph.graph_id
        or (parent_sha256 is not None and metadata.get("parent_sha256") != parent_sha256)
    ):
        raise ValueError("Corrections must match their track, graph and parent")
    for array in (observations, anchors):
        if (
            array.ndim != 2
            or array.shape[1] != OBSERVATION_SIZE
            or not len(array)
            or array.dtype.kind != "f"
            or not np.isfinite(array).all()
            or (abs(array) > 1).any()
            or (array[:, :18] < 0).any()
        ):
            raise ValueError("Correction sensors must be finite, bounded twenty-input arrays")
    if (
        targets.shape != (len(observations), 2)
        or targets.dtype.kind != "f"
        or not np.isfinite(targets).all()
        or (abs(targets) > 1).any()
    ):
        raise ValueError("Corrections require matching finite bounded two-action targets")
    return observations, targets, anchors, metadata


def refine_encoder(
    parent,
    observations,
    teacher_actions,
    anchors,
    *,
    mix=0.3,
    anchor_weight=10.0,
    learning_rate=1e-4,
    snapshots=(25, 100, 400),
    batch_size=256,
    steering_weight=64.0,
    seed=20261101,
):
    """Fit an additive encoder in standardized coordinates, freezing graph and readout.

    Zero initialization exactly preserves the parent's encoder. Each saved candidate
    folds the correction into the ordinary linear encoder; inference gains no extra
    inputs, teacher, history, layers or branches. Selection must use saved candidates,
    because floating-point folding need not reproduce the training expression bitwise.
    """
    if (
        not all(math.isfinite(v) for v in (anchor_weight, learning_rate, steering_weight))
        or anchor_weight < 0
        or learning_rate <= 0
        or steering_weight <= 0
        or type(batch_size) is not int
        or batch_size < 1
        or not snapshots
        or any(type(step) is not int or step < 1 for step in snapshots)
        or tuple(sorted(set(snapshots))) != tuple(snapshots)
    ):
        raise ValueError("Invalid encoder refinement schedule or regularization")
    x, targets, a = (
        torch.as_tensor(item, dtype=torch.float32).detach().clone()
        for item in (observations, teacher_actions, anchors)
    )
    width = parent.encoder.in_features
    if (
        x.ndim != 2
        or a.ndim != 2
        or x.shape[1] != width
        or a.shape[1] != width
        or not len(x)
        or not len(a)
        or targets.shape != (len(x), 2)
        or not all(torch.isfinite(item).all() for item in (x, targets, a))
    ):
        raise ValueError("Expected finite sensor observations and matching two-action targets")
    with torch.no_grad():
        mean = torch.cat((x, a)).mean(dim=0)
        scale = torch.cat((x, a)).std(dim=0, unbiased=False).clamp_min(0.02)
        adjacency = parent.effective_adjacency().detach().clone()
        core = deepcopy(parent).eval().requires_grad_(False)
        base_x, base_a = core.encoder(x), core.encoder(a)
        initial_activity, _ = core._propagate(x)
        initial_logits = core.readout(initial_activity)
        anchor_activity, _ = core._propagate(a)
        anchor_logits = core.readout(anchor_activity)
        delta = mixed_logit_delta(initial_logits, targets, mix).float()
        target_logits = initial_logits + delta
    correction = nn.Linear(width, parent.encoder.out_features)
    nn.init.zeros_(correction.weight)
    nn.init.zeros_(correction.bias)
    optimizer = torch.optim.Adam(correction.parameters(), lr=learning_rate)
    generator = torch.Generator().manual_seed(seed)
    weights = torch.tensor([steering_weight, 1.0])

    def logits(inputs, base):
        activity = (base + correction((inputs - mean) / scale)).tanh()
        for _ in range(PROPAGATION_STEPS):
            activity = nn.functional.linear(activity, adjacency).tanh()
        return core.readout(activity)

    results = []
    for step in range(1, snapshots[-1] + 1):
        indices = torch.randint(len(x), (min(batch_size, len(x)),), generator=generator)
        protected = torch.randint(len(a), (min(batch_size, len(a)),), generator=generator)
        loss = (
            (logits(x[indices], base_x[indices]) - target_logits[indices]).square() * weights
        ).mean()
        loss = (
            loss
            + anchor_weight
            * (
                (logits(a[protected], base_a[protected]) - anchor_logits[protected]).square()
                * weights
            ).mean()
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(correction.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step in snapshots:
            candidate = deepcopy(parent).eval()
            with torch.no_grad():
                folded_weight = correction.weight / scale
                candidate.encoder.weight.add_(folded_weight)
                candidate.encoder.bias.add_(correction.bias - folded_weight @ mean)
                activity, _ = candidate._propagate(x)
                fitted_logits = candidate.readout(activity)
                anchor_difference = (candidate(a) - anchor_logits.tanh()).abs()
                metrics = {
                    "steps": step,
                    "initial_correction_logit_mse": float(delta.square().mean()),
                    "correction_logit_mse": float((fitted_logits - target_logits).square().mean()),
                    "anchor_action_mae": float(anchor_difference.mean()),
                    "anchor_action_max": float(anchor_difference.max()),
                    "folded_vs_training_action_max": float(
                        (fitted_logits.tanh() - logits(x, base_x).tanh()).abs().max()
                    ),
                }
            candidate.training_metadata = {
                **parent.training_metadata,
                "method": "anchored_sensor_encoder_refinement",
                "encoder_fit": metrics,
            }
            results.append((candidate, metrics))
    return results
