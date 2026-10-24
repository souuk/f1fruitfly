"""Anchored ridge corrections of the final neural layer, preserving the fly dynamics."""

from __future__ import annotations

import math
from copy import deepcopy

import torch
from torch import nn


@torch.inference_mode()
def readout_features(actor, observations):
    observations = torch.as_tensor(observations, dtype=torch.float32)
    activity, _ = actor._propagate(observations)
    if isinstance(actor.readout, nn.Sequential):
        activity = actor.readout[:-1](activity)
    return torch.cat(
        (activity.double(), torch.ones((len(activity), 1), dtype=torch.float64)), dim=1
    )


def mixed_logit_delta(parent_logits, teacher_actions, mix):
    if not math.isfinite(mix) or not 0 <= mix <= 1:
        raise ValueError("Teacher mix must be finite and in [0, 1]")
    parent_logits = torch.as_tensor(parent_logits, dtype=torch.float64)
    teacher_actions = torch.as_tensor(teacher_actions, dtype=torch.float64)
    if (
        parent_logits.shape != teacher_actions.shape
        or parent_logits.ndim != 2
        or parent_logits.shape[1] != 2
        or not torch.isfinite(parent_logits).all()
        or not torch.isfinite(teacher_actions).all()
        or (abs(teacher_actions) > 1).any()
    ):
        raise ValueError("Readout targets require finite matching two-action arrays")
    if not mix:
        return torch.zeros_like(parent_logits)
    parent_actions = parent_logits.tanh()
    target = ((1 - mix) * parent_actions + mix * teacher_actions).clamp(-0.99999, 0.99999)
    delta = target.atanh() - parent_logits
    return torch.where(abs(teacher_actions - parent_actions) < 1e-5, 0.0, delta)


def solve_readout_delta(features, targets, anchors, *, anchor_weight, ridge):
    if (
        not math.isfinite(anchor_weight)
        or anchor_weight < 0
        or not math.isfinite(ridge)
        or ridge <= 0
    ):
        raise ValueError("Anchoring must be nonnegative and ridge must be finite and positive")
    x, y, a = (torch.as_tensor(item, dtype=torch.float64) for item in (features, targets, anchors))
    if (
        x.ndim != 2
        or a.ndim != 2
        or y.shape != (len(x), 2)
        or len(x) < 2
        or len(a) < 1
        or a.shape[1] != x.shape[1]
        or not all(torch.isfinite(item).all() for item in (x, y, a))
    ):
        raise ValueError("Ridge correction requires finite compatible feature and target arrays")
    gram = x.T @ x / len(x) + anchor_weight * (a.T @ a) / len(a)
    gram += ridge * torch.eye(x.shape[1], dtype=torch.float64)
    return torch.linalg.solve(gram, x.T @ y / len(x)).T


def corrected_actor(parent, delta, metadata):
    child = deepcopy(parent).eval()
    head = child.readout[-1] if isinstance(child.readout, nn.Sequential) else child.readout
    delta = torch.as_tensor(delta, dtype=head.weight.dtype)
    if delta.shape != (2, head.in_features + 1) or not torch.isfinite(delta).all():
        raise ValueError("Readout correction must match the final layer and be finite")
    with torch.no_grad():
        head.weight.add_(delta[:, :-1])
        head.bias.add_(delta[:, -1])
    child.training_metadata = {
        **parent.training_metadata,
        **metadata,
        "method": "anchored_teacher_readout_ridge",
    }
    return child


@torch.inference_mode()
def refine_pedal_readout(parent, observations, targets, *, mix, ridge, objective="logits"):
    """Fit only the final pedal row; preserve the entire steering function and core."""
    x = readout_features(parent, observations)
    head = parent.readout[-1] if isinstance(parent.readout, nn.Sequential) else parent.readout
    weights = torch.cat((head.weight.double(), head.bias.double()[:, None]), dim=1)
    logits = x @ weights.T
    target_delta = mixed_logit_delta(logits, targets, mix)
    if objective not in ("logits", "actions"):
        raise ValueError("Pedal fitting objective must be logits or actions")
    design = x
    if objective == "actions":
        # Linearize the *action* error at the parent instead of asking a saturated
        # tanh output to cover an arbitrarily large inverse-tanh logit distance.
        # This is a local proposal; autonomous driving still decides acceptance.
        actions = logits.tanh()
        target_delta = mix * (torch.as_tensor(targets, dtype=torch.float64) - actions)
        design = x * (1 - actions[:, 1].square())[:, None]
    target_delta[:, 0] = 0
    delta = solve_readout_delta(design, target_delta, design[:1], anchor_weight=0, ridge=ridge)
    delta[0] = 0
    child = corrected_actor(
        parent, delta, {"teacher_mix": mix, "ridge": ridge, "fit_objective": objective}
    )
    child.training_metadata["method"] = "pedal_only_readout_ridge"
    metrics = {
        "mix": mix,
        "ridge": ridge,
        "objective": objective,
        "pedal_parameter_delta_norm": float(delta[1].norm()),
        "initial_target_mse": float(target_delta[:, 1].square().mean()),
        "linearized_target_mse": float((design @ delta[1] - target_delta[:, 1]).square().mean()),
    }
    if objective == "logits":
        metrics["initial_pedal_target_logit_mse"] = metrics["initial_target_mse"]
        metrics["fitted_pedal_target_logit_mse"] = metrics["linearized_target_mse"]
    return child, metrics


def blend_readout(parent, fitted, fraction):
    """Shrink a fitted correction without changing any neural-core tensor."""
    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("Readout blend fraction must be finite and in [0, 1]")
    original, target = parent.state_dict(), fitted.state_dict()
    if (
        parent.graph_id != fitted.graph_id
        or original.keys() != target.keys()
        or any(
            original[key].shape != target[key].shape
            or not torch.isfinite(target[key]).all()
            or (not key.startswith("readout.") and not torch.equal(original[key], target[key]))
            for key in original
        )
    ):
        raise ValueError(
            "Readout blending requires matching architecture and unchanged neural core"
        )
    child = deepcopy(parent).eval()
    with torch.no_grad():
        for key, value in child.state_dict().items():
            if key.startswith("readout."):
                value.copy_(
                    target[key]
                    if fraction == 1
                    else original[key]
                    if fraction == 0
                    else torch.lerp(original[key], target[key], fraction)
                )
    child.training_metadata = {
        **parent.training_metadata,
        "method": "anchored_readout_blend",
        "blend_fraction": fraction,
        "fitted_method": fitted.training_metadata.get("method"),
    }
    return child


def refine_hidden_readout(
    parent,
    activity,
    target_delta,
    anchor_activity,
    *,
    snapshots=(25, 100, 400),
    anchor_weight=10.0,
    learning_rate=1e-4,
    batch_size=256,
    seed=20261031,
):
    """Fit state-dependent readout changes while keeping the biological core exact.

    Activities are cached outputs of the parent's three graph propagation rounds.
    Correction targets and anchor logits are fixed to the parent throughout training;
    the teacher is never consulted during subsequent autonomous driving.
    """
    if not parent.readout_hidden:
        raise ValueError("Nonlinear refinement requires an existing hidden readout")
    if (
        not math.isfinite(anchor_weight)
        or anchor_weight < 0
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
        or type(batch_size) is not int
        or batch_size < 1
        or not snapshots
        or any(type(step) is not int or step < 1 for step in snapshots)
        or tuple(sorted(set(snapshots))) != tuple(snapshots)
    ):
        raise ValueError("Invalid nonlinear refinement schedule or regularization")
    x, delta, a = (
        torch.as_tensor(item, dtype=torch.float32).detach().clone()
        for item in (activity, target_delta, anchor_activity)
    )
    width = parent.encoder.out_features
    if (
        x.ndim != 2
        or a.ndim != 2
        or x.shape[1] != width
        or a.shape[1] != width
        or not len(x)
        or not len(a)
        or delta.shape != (len(x), 2)
        or not all(torch.isfinite(item).all() for item in (x, delta, a))
    ):
        raise ValueError("Expected finite neural activities and matching two-action deltas")
    child = deepcopy(parent).eval()
    with torch.no_grad():
        baseline = parent.readout(x).detach()
        target = baseline + delta
        anchor_logits = parent.readout(a).detach()
    optimizer = torch.optim.Adam(child.readout.parameters(), lr=learning_rate)
    rng = torch.Generator().manual_seed(seed)
    results = []
    for step in range(1, snapshots[-1] + 1):
        selected = torch.randint(len(x), (min(batch_size, len(x)),), generator=rng)
        anchored = torch.randint(len(a), (min(batch_size, len(a)),), generator=rng)
        correction_loss = (child.readout(x[selected]) - target[selected]).square().mean()
        anchor_loss = (child.readout(a[anchored]) - anchor_logits[anchored]).square().mean()
        loss = correction_loss + anchor_weight * anchor_loss
        if not torch.isfinite(loss):
            raise ValueError("Non-finite nonlinear readout loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(child.readout.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step in snapshots:
            with torch.no_grad():
                anchor_actions = (child.readout(a).tanh() - anchor_logits.tanh()).abs()
                metrics = {
                    "steps": step,
                    "correction_logit_mse": float((child.readout(x) - target).square().mean()),
                    "initial_correction_logit_mse": float(delta.square().mean()),
                    "anchor_action_mae": float(anchor_actions.mean()),
                    "anchor_action_max": float(anchor_actions.max()),
                }
            candidate = deepcopy(child).eval()
            candidate.training_metadata = {
                **parent.training_metadata,
                "method": "anchored_hidden_readout_distillation",
                "readout_fit": metrics,
            }
            results.append((candidate, metrics))
    return results
