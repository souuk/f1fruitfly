"""Ordered independent neural rollouts in spawned single-thread CPU workers."""

from __future__ import annotations

import atexit
import hashlib
import multiprocessing
import signal
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import torch

from flydriver.environment import DrivingEnv
from flydriver.learning import load_driving_controller, rollout
from flydriver.resources import available_cpu_count
from flydriver.track import Track

_environment = _actor = _stop = _seconds = None


def _initialize(graph, checkpoint, digest, max_seconds, seconds, stop):
    global _environment, _actor, _stop, _seconds
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    torch.set_num_threads(1)
    path = Path(checkpoint)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Evaluation checkpoint changed before worker initialization")
    _environment = DrivingEnv(track=Track.shanghai(), max_seconds=max_seconds)
    _actor = load_driving_controller(path, graph, _environment.track)
    _stop, _seconds = stop, seconds
    atexit.register(_environment.close)


def _run(start):
    @torch.inference_mode()
    def policy(observation):
        return _actor(torch.from_numpy(observation)).numpy()

    return rollout(_environment, policy, start, seconds=_seconds, stop_requested=_stop.is_set)


def parallel_rollouts(
    graph, checkpoint, starts, *, workers, max_seconds=600, seconds=None, stop_requested=None
):
    if type(workers) is not int or not 1 <= workers <= available_cpu_count():
        raise ValueError("Evaluation workers must fit available logical CPUs")
    if not starts:
        raise ValueError("Evaluation requires at least one start")
    if stop_requested is not None and stop_requested():
        raise InterruptedError("Driving evaluation cancelled; no partial score is valid")
    checkpoint = Path(checkpoint).resolve()
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    context = multiprocessing.get_context("spawn")
    stop = context.Event()
    with ProcessPoolExecutor(
        max_workers=min(workers, len(starts)),
        mp_context=context,
        initializer=_initialize,
        initargs=(graph, str(checkpoint), digest, max_seconds, seconds, stop),
    ) as pool:
        futures = []
        try:
            for start in starts:
                futures.append(pool.submit(_run, start))
            pending = set(futures)
            while pending:
                if stop_requested is not None and stop_requested():
                    raise InterruptedError(
                        "Driving evaluation cancelled; no partial score is valid"
                    )
                done, pending = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
                for future in done:
                    future.result()  # Propagate failures before accepting any aggregate.
            if stop_requested is not None and stop_requested():
                raise InterruptedError("Driving evaluation cancelled; no partial score is valid")
            if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != digest:
                raise ValueError("Evaluation checkpoint changed during driving")
            return [future.result() for future in futures]
        finally:
            stop.set()
            for future in futures:
                future.cancel()
