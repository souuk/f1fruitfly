"""Audit cold starts and disturbed neural continuations without publishing lap records."""

from __future__ import annotations

import argparse
import hashlib
import multiprocessing
import signal
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from flydriver.environment import DrivingEnv
from flydriver.evaluation_workers import parallel_rollouts
from flydriver.graph import load_graph
from flydriver.learning import load_driving_controller, write_report
from flydriver.resources import training_thread_count
from flydriver.rl_recovery import capture_driving_state, restore_driving_state
from flydriver.track import SHANGHAI_TRACK_ID, Track

MARKS = (500, 1000, 1500, 2000, 3000, 4000, 4500, 5000)
DISTURBANCES = ((0.0, 0.0), (-0.5, 0.0), (0.5, 0.0), (0.0, -0.02), (0.0, 0.02))
_actor = _stop = None


def initialize_worker(checkpoint, digest, stop=None):
    global _actor, _stop
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    torch.set_num_threads(1)
    path = Path(checkpoint)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Audit checkpoint changed before worker initialization")
    _actor = load_driving_controller(path, load_graph(), Track.shanghai())
    _stop = stop


@torch.inference_mode()
def capture_marks(actor, env, marks=MARKS):
    """Use a complete neural source lap; track distance selects offline test states only."""
    observation, _ = env.reset()
    states = {}
    while not env.done:
        for mark in marks:
            if env.tracker.high_water * env.track.length >= mark and mark not in states:
                states[mark] = capture_driving_state(env)
        observation, _, _, _, _ = env.step(actor(torch.from_numpy(observation)).numpy())
    if not env.tracker.complete or not env.tracker.valid or len(states) != len(marks):
        raise ValueError("Recovery audit requires a complete valid neural source lap")
    return states


@torch.inference_mode()
def continue_state(actor, env, job, *, stop_requested=None):
    mark, state, lateral, angle = job
    env.reset()
    result = {
        "track_id": SHANGHAI_TRACK_ID,
        "source_mark_m": mark,
        "lateral_displacement_m": lateral,
        "heading_displacement_rad": angle,
        # A displaced continuation is deliberately ineligible for a lap record.
        "lap_time_seconds": None,
        "completed_remaining_route": False,
    }
    try:
        observation = restore_driving_state(env, state, lateral=lateral, angle=angle)
    except ValueError:
        return {**result, "legal_initial_footprint": False, "reason": "outside_road_at_reset"}
    initial = env.tracker.high_water * env.track.length
    while not env.done:
        if stop_requested is not None and stop_requested():
            raise InterruptedError("Recovery audit cancelled; no partial result is valid")
        observation, _, _, _, _ = env.step(actor(torch.from_numpy(observation)).numpy())
    return {
        **result,
        "legal_initial_footprint": True,
        "completed_remaining_route": bool(env.tracker.complete and env.tracker.valid),
        "source_distance_m": initial,
        "new_distance_after_disturbance_m": max(
            0.0, env.tracker.high_water * env.track.length - initial
        ),
        "reason": env.tracker.reason or "remaining_route_complete",
    }


def run_continuation(job):
    env = DrivingEnv(track=Track.shanghai(), max_seconds=600)
    try:
        return continue_state(_actor, env, job, stop_requested=_stop.is_set if _stop else None)
    finally:
        env.close()


def recovery_summary(rows):
    legal = [row for row in rows if row["legal_initial_footprint"]]
    controls = [
        row
        for row in legal
        if row["lateral_displacement_m"] == row["heading_displacement_rad"] == 0
    ]
    disturbed = [row for row in legal if row not in controls]
    return {
        "attempts": len(rows),
        "legal_starts": len(legal),
        "outside_road_starts": len(rows) - len(legal),
        "completed_remaining_routes": sum(row["completed_remaining_route"] for row in legal),
        "control_completed": sum(row["completed_remaining_route"] for row in controls),
        "control_attempts": len(controls),
        "disturbed_completed": sum(row["completed_remaining_route"] for row in disturbed),
        "disturbed_legal_attempts": len(disturbed),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="append", required=True, help="NAME=PATH")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    threads = training_thread_count()
    if not 1 <= args.workers <= threads or args.output.exists():
        raise ValueError("Use fresh output and workers within the 75% CPU pool")
    named = [item.split("=", 1) for item in args.checkpoint]
    if any(len(item) != 2 or not item[0] for item in named) or len(
        {item[0] for item in named}
    ) != len(named):
        raise ValueError("Checkpoints need distinct NAME=PATH labels")
    report = {
        "track_id": SHANGHAI_TRACK_ID,
        "graph_id": load_graph().graph_id,
        "task": "additional_gate_starts_and_disturbed_continuations",
        "promotion_eligible": False,
        "max_seconds": 600,
        "workers": args.workers,
        "models": {},
    }
    started = time.perf_counter()
    try:
        torch.set_num_threads(1)
        for name, value in named:
            path = Path(value)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            actor = load_driving_controller(path, load_graph(), Track.shanghai())
            env = DrivingEnv(track=Track.shanghai(), max_seconds=600)
            try:
                states = capture_marks(actor, env)
            finally:
                env.close()
            cold = parallel_rollouts(
                load_graph(),
                path,
                [{"start_gate": gate} for gate in range(32)],
                workers=args.workers,
                max_seconds=600,
            )
            jobs = [
                (mark, state, lateral, angle)
                for mark, state in states.items()
                for lateral, angle in DISTURBANCES
            ]
            context = multiprocessing.get_context("spawn")
            stop = context.Event()
            with ProcessPoolExecutor(
                max_workers=args.workers,
                mp_context=context,
                initializer=initialize_worker,
                initargs=(str(path.resolve()), digest, stop),
            ) as pool:
                futures = [pool.submit(run_continuation, job) for job in jobs]
                try:
                    recovery = [future.result() for future in futures]
                finally:
                    stop.set()
                    for future in futures:
                        future.cancel()
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError("Audit checkpoint changed during evaluation")
            report["models"][name] = {
                "checkpoint_sha256": digest,
                "cold_start_completed": sum(row["lap_complete"] for row in cold),
                "cold_start_attempts": len(cold),
                "cold_start_runs": cold,
                "recovery_summary": recovery_summary(recovery),
                "recovery_runs": recovery,
            }
            report["wall_seconds"] = time.perf_counter() - started
            write_report(args.output, report)
            print(
                {
                    name: {
                        k: v
                        for k, v in report["models"][name].items()
                        if k.endswith("completed") or k == "recovery_summary"
                    }
                },
                flush=True,
            )
    finally:
        torch.set_num_threads(threads)


if __name__ == "__main__":
    main()
