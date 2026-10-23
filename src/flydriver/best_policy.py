"""Persist the strongest independently evaluated Shanghai fly across training sessions."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import statistics
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

from flydriver.graph import FlyGraph
from flydriver.learning import driving_score, full_lap_starts, load_driving_controller, write_report
from flydriver.storage import atomic_replace
from flydriver.track import SHANGHAI_TRACK_ID, Track

BUNDLED_POLICY_PATH = Path(__file__).parent / "assets" / "imitation.pt"
BUNDLED_BEST_PATH = BUNDLED_POLICY_PATH.with_name("best-fly.json")
BEST_POLICY_STORE = Path("artifacts/best-fly.json")
EVALUATION_RUNS = 10
EVALUATION_SECONDS = 600
EVALUATION_PROTOCOL = {"version": 1, "runs": 10, "max_seconds": 600, "start_seed": 20261022}


class BestPolicyStore:
    def __init__(
        self,
        graph: FlyGraph,
        path: Path = BEST_POLICY_STORE,
        *,
        bundled_checkpoint: Path = BUNDLED_POLICY_PATH,
        bundled_state: Path = BUNDLED_BEST_PATH,
    ):
        self.graph, self.path = graph, path
        self.bundled_checkpoint, self.bundled_state = bundled_checkpoint, bundled_state
        self.state, self.checkpoint = self._read()
        self._locked = False

    def _validate(self, state: dict, checkpoint: Path) -> None:
        if not isinstance(state, dict) or (
            state.get("version") != 1
            or state.get("track_id") != SHANGHAI_TRACK_ID
            or state.get("graph_id") != self.graph.graph_id
            or state.get("evaluation_protocol") != EVALUATION_PROTOCOL
            or type(state.get("epochs_trained")) is not int
            or type(state.get("selected_global_epoch")) is not int
            or not 0 <= state["selected_global_epoch"] <= state["epochs_trained"]
        ):
            raise ValueError(
                "Best fly has incompatible track, graph, evaluation, or epoch metadata"
            )
        digest = state.get("checkpoint_sha256")
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError("Best fly requires a valid checkpoint hash")
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != digest:
            raise ValueError("Best fly checkpoint hash does not match its recorded evaluation")
        self._validate_evaluation(state["evaluation"], digest)
        load_driving_controller(checkpoint, self.graph, Track.shanghai())

    def _validate_evaluation(self, result: dict, digest: str) -> None:
        if (
            result.get("track_id") != SHANGHAI_TRACK_ID
            or result.get("graph_id") != self.graph.graph_id
            or result.get("checkpoint_sha256") != digest
            or result.get("driver") != "learned_sensor_only"
            or result.get("task") != "full_laps"
            or result.get("max_seconds") != EVALUATION_SECONDS
            or len(result.get("runs", [])) != EVALUATION_RUNS
        ):
            raise ValueError("Best fly comparisons require ten unassisted Shanghai full-lap starts")
        runs = result["runs"]
        if [run["start"] for run in runs] != full_lap_starts(EVALUATION_RUNS):
            raise ValueError("Best fly comparisons require the same fixed starts")
        times = [run["lap_time_seconds"] for run in runs if run["lap_complete"]]
        distance = statistics.mean(run["route_distance_reached_m"] for run in runs)
        median = statistics.median(times) if times else None
        if (
            result["completion_rate"] != len(times) / EVALUATION_RUNS
            or result["median_valid_lap_time_seconds"] != median
            or not math.isclose(result["mean_route_distance_reached_m"], distance, abs_tol=1e-6)
        ):
            raise ValueError("Best fly aggregate metrics must match its measured runs")
        driving_score(result)

    def _read(self):
        try:
            bundled = json.loads(self.bundled_state.read_text(encoding="utf-8"))
            self._validate(bundled, self.bundled_checkpoint)
            if not self.path.is_file():
                return bundled, self.bundled_checkpoint
            local = json.loads(self.path.read_text(encoding="utf-8"))
            digest = local.get("checkpoint_sha256", "")
            if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                raise ValueError("Best fly requires a valid checkpoint hash")
            checkpoint = self.path.with_suffix("") / f"{digest}.pt"
            self._validate(local, checkpoint)
            if driving_score(bundled["evaluation"]) > driving_score(local["evaluation"]):
                bundled["epochs_trained"] = max(bundled["epochs_trained"], local["epochs_trained"])
                return bundled, self.bundled_checkpoint
            local["epochs_trained"] = max(local["epochs_trained"], bundled["epochs_trained"])
            return local, checkpoint
        except (KeyError, TypeError, AttributeError, json.JSONDecodeError) as error:
            raise ValueError(
                "Invalid best-fly record; its checkpoint and evaluation are required"
            ) from error

    def _persist(self) -> None:
        if not self._locked:
            raise RuntimeError("Updating the best fly requires a training session")
        destination = self.path.with_suffix("") / f"{self.state['checkpoint_sha256']}.pt"
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination != self.checkpoint:
            raw = self.checkpoint.read_bytes()
            if hashlib.sha256(raw).hexdigest() != self.state["checkpoint_sha256"]:
                raise ValueError("Checkpoint changed before best-fly promotion")
            if not destination.exists():
                temporary = destination.with_name(destination.name + f".{uuid4().hex}.tmp")
                temporary.write_bytes(raw)
                atomic_replace(temporary, destination)
            elif (
                hashlib.sha256(destination.read_bytes()).hexdigest()
                != self.state["checkpoint_sha256"]
            ):
                raise ValueError("Saved best-fly snapshot has a different checkpoint hash")
            self.checkpoint = destination
        temporary = self.path.with_name(self.path.name + f".{uuid4().hex}.tmp")
        write_report(temporary, self.state)
        atomic_replace(temporary, self.path)

    @contextmanager
    def training_session(self):
        """One writer per store; readers use atomic manifests and immutable weight snapshots."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_suffix(".lock").open("a+b") as lock:
            lock.seek(0, os.SEEK_END)
            if lock.tell() == 0:
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise ValueError(
                    "Another training session is updating this best-fly record"
                ) from error
            self._locked = True
            try:
                self.state, self.checkpoint = self._read()
                self._persist()
                yield self
            finally:
                self._locked = False
                lock.seek(0)
                if os.name == "nt":
                    msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(lock, fcntl.LOCK_UN)

    def record_epoch(self, global_epoch: int) -> None:
        if not self._locked:
            raise RuntimeError("Updating the best fly requires a training session")
        if type(global_epoch) is not int or global_epoch < self.state["epochs_trained"]:
            raise ValueError("Global trained epochs cannot move backwards")
        self.state["epochs_trained"] = global_epoch
        self._persist()

    def consider(self, checkpoint: Path, evaluation: dict, global_epoch: int) -> bool:
        if not self._locked:
            raise RuntimeError("Updating the best fly requires a training session")
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        self._validate_evaluation(evaluation, digest)
        if not 0 <= global_epoch <= self.state["epochs_trained"]:
            raise ValueError("Selected global epoch must be within completed training")
        if driving_score(evaluation) <= driving_score(self.state["evaluation"]):
            return False
        load_driving_controller(checkpoint, self.graph, Track.shanghai())
        self.state = {
            **self.state,
            "selected_global_epoch": global_epoch,
            "checkpoint_sha256": digest,
            "evaluation": deepcopy(evaluation),
        }
        self.checkpoint = checkpoint
        self._persist()
        return True
