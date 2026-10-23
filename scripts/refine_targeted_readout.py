"""Fit local teacher recovery corrections, then select solely by unassisted driving."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from refine_policy_bias import eligible, measured_evaluation, worker_setup

from flydriver.best_policy import BestPolicyStore
from flydriver.encoder_refinement import load_corrections, refine_encoder
from flydriver.environment import DrivingEnv
from flydriver.graph import load_graph
from flydriver.learning import (
    driving_score,
    load_demonstrations,
    load_driving_controller,
    write_report,
)
from flydriver.racing import DEFAULT_RACING_PLAN, RacingTeacher
from flydriver.readout_refinement import (
    blend_readout,
    corrected_actor,
    mixed_logit_delta,
    readout_features,
    refine_hidden_readout,
    solve_readout_delta,
)
from flydriver.resources import training_thread_count
from flydriver.rl_recovery import capture_driving_state, restore_driving_state
from flydriver.track import SHANGHAI_TRACK_ID, Track


@torch.inference_mode()
def collect_corrections(parent, baseline, base_data):
    track = Track.shanghai()
    teacher = RacingTeacher.load(DEFAULT_RACING_PLAN, track)
    env = DrivingEnv(track=track)
    start = max(baseline["evaluation"]["runs"], key=lambda r: r["route_distance_reached_m"])[
        "start"
    ]
    observation, _ = env.reset(options=start)
    correction_obs, targets, anchors, states = [], [], [], {}
    step = 0
    while not env.done:
        distance = env.tracker.high_water * track.length
        if step % 2 == 0:
            if distance < 1000:
                anchors.append(observation.copy())
            elif distance <= 1400:
                correction_obs.append(observation.copy())
                targets.append(teacher.action(env.car))
        for mark in (900, 1100, 1300, 1400):
            if distance >= mark and mark not in states:
                states[mark] = capture_driving_state(env)
        observation, _, _, _, _ = env.step(parent(torch.from_numpy(observation)).numpy())
        step += 1
    episodes = []
    for mark, state in states.items():
        for lateral, angle in ((0, 0), (-0.1, 0), (0.1, 0), (0, -0.004), (0, 0.004)):
            env.reset()
            observation = restore_driving_state(env, state, lateral=lateral, angle=angle)
            env.max_ticks = env.ticks + 120 * 120
            local_obs, local_targets = [], []
            ticks = 0
            while not env.done and env.tracker.high_water * track.length < 2500:
                action = teacher.action(env.car)
                if ticks % 2 == 0:
                    local_obs.append(observation.copy())
                    local_targets.append(action.copy())
                observation, _, _, _, _ = env.step(action)
                ticks += 1
            distance = env.tracker.high_water * track.length
            accepted = distance >= 2100
            episodes.append(
                {
                    "start_m": mark,
                    "lateral": lateral,
                    "angle": angle,
                    "distance_m": distance,
                    "accepted": accepted,
                    "reason": env.tracker.reason,
                    "teacher_only": True,
                }
            )
            if accepted:
                correction_obs.extend(local_obs)
                targets.extend(local_targets)
    env.close()
    observations, _, _, _ = load_demonstrations(base_data, load_graph())
    rng = np.random.default_rng(20261028)
    anchors.extend(
        observations[rng.choice(len(observations), min(4096, len(observations)), replace=False)]
    )
    metadata = {
        "track_id": SHANGHAI_TRACK_ID,
        "graph_id": load_graph().graph_id,
        "parent_sha256": baseline["checkpoint_sha256"],
        "teacher_plan_sha256": hashlib.sha256(DEFAULT_RACING_PLAN.read_bytes()).hexdigest(),
        "base_data_sha256": hashlib.sha256(base_data.read_bytes()).hexdigest(),
        "episodes": episodes,
    }
    return np.asarray(correction_obs), np.asarray(targets), np.asarray(anchors), metadata


@torch.inference_mode()
def prefix_anchors(parent, baseline):
    """Protect the successful prefix across every canonical start, not just the best."""
    env = DrivingEnv(track=Track.shanghai())
    observations = []
    try:
        for run in baseline["evaluation"]["runs"]:
            observation, _ = env.reset(options=run["start"])
            step = 0
            while not env.done and env.tracker.high_water * env.track.length < 1000:
                if step % 2 == 0:
                    observations.append(observation.copy())
                observation, _, _, _, _ = env.step(parent(torch.from_numpy(observation)).numpy())
                step += 1
    finally:
        env.close()
    return np.asarray(observations)


def generate_candidates(
    parent, obs, targets, anchors, *, nonlinear, encoder=False, blend_reports=()
):
    if encoder:
        for mix in (0.1, 0.3, 1.0):
            for anchor_weight in (1.0, 10.0):
                for candidate, metrics in refine_encoder(
                    parent, obs, targets, anchors, mix=mix, anchor_weight=anchor_weight
                ):
                    yield candidate, {"mix": mix, "anchor_weight": anchor_weight, **metrics}
        return
    if blend_reports:
        for source, report in blend_reports:
            promising = sorted(
                report["candidates"], key=lambda c: driving_score(c["canonical"]), reverse=True
            )[:3]
            for candidate in promising:
                path = Path(candidate["path"])
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest != candidate["canonical"]["checkpoint_sha256"]:
                    raise ValueError("Fitted checkpoint no longer matches its measured hash")
                fitted = load_driving_controller(path, load_graph(), Track.shanghai())
                for fraction in (0.003, 0.01, 0.03, 0.1):
                    yield (
                        blend_readout(parent, fitted, fraction),
                        {
                            "blend_fraction": fraction,
                            "fitted_checkpoint": str(path),
                            "fitted_sha256": digest,
                            "source_report": str(source),
                        },
                    )
        return
    if nonlinear:
        with torch.no_grad():
            activity, _ = parent._propagate(torch.as_tensor(obs))
            anchor_activity, _ = parent._propagate(torch.as_tensor(anchors))
            logits = parent.readout(activity)
        for mix in (0.1, 0.3):
            delta = mixed_logit_delta(logits, targets, mix)
            for anchor_weight in (10.0, 100.0):
                for learning_rate in (1e-5, 1e-4):
                    fitted = refine_hidden_readout(
                        parent,
                        activity,
                        delta,
                        anchor_activity,
                        anchor_weight=anchor_weight,
                        learning_rate=learning_rate,
                    )
                    for candidate, metrics in fitted:
                        yield (
                            candidate,
                            {
                                "mix": mix,
                                "anchor_weight": anchor_weight,
                                "learning_rate": learning_rate,
                                **metrics,
                            },
                        )
        return
    x, a = readout_features(parent, obs), readout_features(parent, anchors)
    head = parent.readout[-1]
    weights = torch.cat(
        (head.weight.detach().double(), head.bias.detach().double()[:, None]), dim=1
    )
    logits = x @ weights.T
    for mix in (0.03, 0.1, 0.3, 1.0):
        for anchor_weight in (0.1, 1.0, 10.0):
            for ridge in (0.0001, 0.01):
                delta = solve_readout_delta(
                    x,
                    mixed_logit_delta(logits, targets, mix),
                    a,
                    anchor_weight=anchor_weight,
                    ridge=ridge,
                )
                yield (
                    corrected_actor(parent, delta, {}),
                    {
                        "mix": mix,
                        "anchor_weight": anchor_weight,
                        "ridge": ridge,
                        "delta_norm": float(delta.norm()),
                    },
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cpu-percent", type=float, default=75)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument(
        "--nonlinear", action="store_true", help="Refine the existing hidden readout"
    )
    parser.add_argument("--blend-report", type=Path, action="append", default=[])
    parser.add_argument("--encoder", action="store_true", help="Refine only the sensor encoder")
    args = parser.parse_args()
    if args.encoder and (args.nonlinear or args.blend_report):
        raise ValueError("Choose encoder, nonlinear readout or readout blending")
    if args.blend_report and (args.nonlinear or args.dataset):
        raise ValueError("Blending existing candidates is separate from fitting new corrections")
    threads = training_thread_count(cpu_percent=args.cpu_percent)
    if not 1 <= args.workers <= threads or args.output.exists():
        raise ValueError("Choose a fresh output directory and workers within the CPU budget")
    args.output.mkdir(parents=True)
    report = {
        "track_id": SHANGHAI_TRACK_ID,
        "method": "anchored_sensor_encoder_refinement"
        if args.encoder
        else "anchored_readout_blend"
        if args.blend_report
        else "anchored_hidden_readout_distillation"
        if args.nonlinear
        else "anchored_teacher_readout_ridge",
        "workers": args.workers,
        "cpu_percent": args.cpu_percent,
        "candidates": [],
    }
    started = time.perf_counter()
    store = BestPolicyStore(load_graph())
    try:
        with store.training_session():
            baseline = deepcopy(store.state)
            parent = load_driving_controller(store.checkpoint, load_graph(), Track.shanghai())
            initial = args.output / "initial.pt"
            initial.write_bytes(store.checkpoint.read_bytes())
            torch.set_num_threads(1)
            blend_reports = []
            if args.blend_report:
                for path in args.blend_report:
                    previous = json.loads(path.read_text())
                    if (
                        previous["track_id"] != SHANGHAI_TRACK_ID
                        or previous["initial_best"]["checkpoint_sha256"]
                        != baseline["checkpoint_sha256"]
                    ):
                        raise ValueError("Blend reports must match the parent best and track")
                    blend_reports.append((path, previous))
                metadata = {"source_reports": [str(p) for p in args.blend_report]}
                obs, targets, anchors = np.empty((0, 20)), np.empty((0, 2)), np.empty((0, 20))
            elif args.dataset:
                obs, targets, anchors, metadata = load_corrections(
                    args.dataset, load_graph(), parent_sha256=baseline["checkpoint_sha256"]
                )
            else:
                obs, targets, anchors, metadata = collect_corrections(
                    parent, baseline, Path("data/demonstrations/visible-recovery.npz")
                )
            if args.nonlinear or args.encoder:
                extra = prefix_anchors(parent, baseline)
                anchors = np.concatenate((anchors, extra))
                metadata["extra_canonical_prefix_anchors"] = len(extra)
            np.savez_compressed(
                args.output / "corrections.npz",
                observations=obs,
                targets=targets,
                anchors=anchors,
                metadata=json.dumps(metadata),
            )
            torch.set_num_threads(threads)
            epoch = store.state["epochs_trained"] + 1
            paths, configs = [], []
            for candidate, config in generate_candidates(
                parent,
                obs,
                targets,
                anchors,
                nonlinear=args.nonlinear,
                encoder=args.encoder,
                blend_reports=blend_reports,
            ):
                config.update(
                    selected_global_epoch=epoch,
                    parent_global_epoch=baseline["selected_global_epoch"],
                )
                candidate.training_metadata.update(config)
                path = args.output / f"candidate-{len(paths):02d}.pt"
                candidate.save(path)
                paths.append(path)
                configs.append(config)
            torch.set_num_threads(1)
            with ProcessPoolExecutor(
                max_workers=args.workers,
                initializer=worker_setup,
                mp_context=multiprocessing.get_context("spawn"),
            ) as pool:
                evaluations = list(pool.map(measured_evaluation, [(str(p), False) for p in paths]))
                promising = sorted(
                    (
                        i
                        for i, result in enumerate(evaluations)
                        if driving_score(result) > driving_score(baseline["evaluation"])
                    ),
                    key=lambda i: driving_score(evaluations[i]),
                    reverse=True,
                )[:3]
                validation = list(
                    pool.map(
                        measured_evaluation,
                        [(str(initial), True, 20261030)]
                        + [(str(paths[i]), True, 20261030) for i in promising],
                    )
                )
            selected = None
            for index, result in enumerate(evaluations):
                report["candidates"].append(
                    {"path": str(paths[index]), "config": configs[index], "canonical": result}
                )
            for index, result in zip(promising, validation[1:], strict=True):
                report["candidates"][index]["validation"] = result
                if selected is None and eligible(
                    evaluations[index], result, baseline["evaluation"], validation[0]
                ):
                    selected = index
            store.record_epoch(epoch)
            report.update(
                initial_best=baseline,
                correction_metadata=metadata,
                correction_count=len(obs),
                anchor_count=len(anchors),
                validation_baseline=validation[0],
                selected_index=selected,
                promoted=selected is not None
                and store.consider(paths[selected], evaluations[selected], epoch),
                global_best=deepcopy(store.state),
                wall_seconds=time.perf_counter() - started,
            )
            write_report(args.output / "report.json", report)
            print(
                {
                    "selected": selected,
                    "best_epoch": store.state["selected_global_epoch"],
                    "mean_m": store.state["evaluation"]["mean_route_distance_reached_m"],
                    "wall_seconds": report["wall_seconds"],
                }
            )
    finally:
        torch.set_num_threads(threads)


if __name__ == "__main__":
    main()
