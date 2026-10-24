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


@torch.inference_mode()
def refine_bounded_readout(parent, observations, targets, *, logit_limits, ridge):
    """Fit teacher directions with a measured per-output trust bound on source states.

    The bound applies to the recorded observations, not all possible future states.
    Compiling the corrections into ordinary weights adds no runtime action filter.
    """
    limits = torch.as_tensor(logit_limits, dtype=torch.float64)
    if limits.shape != (2,) or not torch.isfinite(limits).all() or (limits < 0).any():
        raise ValueError("Trust limits require two finite nonnegative logit changes")
    x = readout_features(parent, observations)
    head = parent.readout[-1] if isinstance(parent.readout, nn.Sequential) else parent.readout
    weights = torch.cat((head.weight.double(), head.bias.double()[:, None]), dim=1)
    logits = x @ weights.T
    # Validate targets through the same action/shape checks as ordinary refinement.
    desired = mixed_logit_delta(logits, targets, 1).clamp(-limits, limits)
    delta = solve_readout_delta(x, desired, x[:1], anchor_weight=0, ridge=ridge)
    measured = (x @ delta.T).abs().amax(0)
    shrink = torch.minimum(torch.ones(2, dtype=torch.float64), limits / measured.clamp_min(1e-30))
    delta *= shrink[:, None]
    # Ensure exact preservation for a disabled row, including float32 conversion.
    delta[limits == 0] = 0
    child = corrected_actor(
        parent,
        delta,
        {
            "method": "bounded_teacher_readout_ridge",
            "source_logit_limits": limits.tolist(),
            "ridge": ridge,
        },
    )
    child.training_metadata["method"] = "bounded_teacher_readout_ridge"
    # Recompute the bound after compiling to the checkpoint's float32 weights.
    child_head = child.readout[-1] if isinstance(child.readout, nn.Sequential) else child.readout
    saved_weights = torch.cat(
        (child_head.weight.double(), child_head.bias.double()[:, None]), dim=1
    )
    actual = x @ (saved_weights - weights).T
    return child, {
        "logit_limits": limits.tolist(),
        "ridge": ridge,
        "source_max_abs_logit_change": actual.abs().amax(0).tolist(),
        "source_action_mae": ((logits + actual).tanh() - logits.tanh()).abs().mean(0).tolist(),
        "parameter_delta_norm": delta.norm(dim=1).tolist(),
    }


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


def distill_readout(
    parent,
    observations,
    targets,
    episodes,
    *,
    snapshots=(1, 25, 100, 200),
    learning_rate=0.001,
    batch_size=512,
    steering_weight=64.0,
    seed=149,
    on_epoch=None,
):
    """Fit the existing nonlinear readout on cached fly activity with logit targets.

    Standardization is folded back into the same first readout layer when saving.
    The graph, input encoder and inference architecture never change. Whole source
    episodes are held out; driving gates must independently decide publication.
    """
    import numpy as np

    if (
        not parent.readout_hidden
        or not snapshots
        or tuple(sorted(set(snapshots))) != tuple(snapshots)
        or any(type(value) is not int or value < 1 for value in snapshots)
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
        or type(batch_size) is not int
        or batch_size < 1
        or not math.isfinite(steering_weight)
        or steering_weight <= 0
    ):
        raise ValueError("Invalid nonlinear readout distillation schedule")
    obs = torch.as_tensor(observations, dtype=torch.float32)
    actions = torch.as_tensor(targets, dtype=torch.float32)
    ids = np.asarray(episodes)
    if (
        obs.ndim != 2
        or obs.shape[1] != parent.encoder.in_features
        or actions.shape != (len(obs), 2)
        or ids.shape != (len(obs),)
        or ids.dtype.kind not in "iu"
        or len(np.unique(ids)) < 2
        or not torch.isfinite(obs).all()
        or not torch.isfinite(actions).all()
        or (actions.abs() > 1).any()
    ):
        raise ValueError("Distillation needs finite sensors/actions and independent episode IDs")
    rng = np.random.default_rng(seed)
    shuffled_ids = rng.permutation(np.unique(ids))
    validation_ids = shuffled_ids[: max(1, len(shuffled_ids) // 5)]
    validation = torch.from_numpy(np.isin(ids, validation_ids))
    train = torch.where(~validation)[0]
    with torch.no_grad():
        activity = torch.cat([parent._propagate(part)[0] for part in obs.split(4096)])
        mean = activity[train].mean(0)
        scale = activity[train].std(0, unbiased=False).clamp_min(0.005)
        x = (activity - mean) / scale
        expected = actions.clamp(-0.999, 0.999).atanh()
        readout = deepcopy(parent.readout).train()
        readout[0].bias.add_(readout[0].weight @ mean)
        readout[0].weight.mul_(scale)
    optimizer = torch.optim.Adam(readout.parameters(), lr=learning_rate)
    weights = torch.tensor([steering_weight, 1.0])
    generator = torch.Generator().manual_seed(seed)
    for epoch in range(1, snapshots[-1] + 1):
        total = 0.0
        permutation = train[torch.randperm(len(train), generator=generator)]
        for indices in permutation.split(batch_size):
            prediction = readout(x[indices])
            loss = ((prediction - expected[indices]).square() * weights).mean()
            if not torch.isfinite(loss):
                raise ValueError("Non-finite readout distillation loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(readout.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()) * len(indices)
        if on_epoch is not None:
            on_epoch(epoch)
        if epoch not in snapshots:
            continue
        with torch.no_grad():
            predicted = readout(x[validation])
            fit = {
                "epoch": epoch,
                "train_logit_weighted_mse": total / len(train),
                "validation_logit_weighted_mse": float(
                    ((predicted - expected[validation]).square() * weights).mean()
                ),
                "validation_action_mse": (predicted.tanh() - actions[validation])
                .square()
                .mean(0)
                .tolist(),
                "validation_episode_ids": validation_ids.tolist(),
                "train_samples": len(train),
                "validation_samples": int(validation.sum()),
                "target_action_clip": 0.999,
                "steering_weight": steering_weight,
            }
            candidate = deepcopy(parent).eval()
            candidate.readout.load_state_dict(readout.state_dict())
            candidate.readout[0].weight.div_(scale)
            candidate.readout[0].bias.sub_(candidate.readout[0].weight @ mean)
            candidate.training_metadata = {
                **parent.training_metadata,
                "method": "cached_fly_activity_logit_distillation",
                "learning_rate": learning_rate,
                "batch_size": batch_size,
                "epoch_unit": "dataset_pass_on_cached_fly_activity",
                "readout_fit": fit,
            }
        yield candidate, fit
