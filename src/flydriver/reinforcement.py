"""Resumable, CPU-first PPO training of the real-connectivity Shanghai fly actor."""

from __future__ import annotations

import hashlib
import json
import math
import random
import signal
import sys
import time
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np
import stable_baselines3 as sb3
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from flydriver.best_policy import BestPolicyStore
from flydriver.graph import load_graph
from flydriver.learning import evaluate, load_driving_controller, write_report
from flydriver.resources import training_thread_count
from flydriver.rl_environment import LESSONS, CurriculumEnv, WorkerFactory
from flydriver.rl_policy import FlyActorCritic, FlyPPO
from flydriver.rl_recovery import build_recovery_bank, validate_recovery_bank
from flydriver.sensing import OBSERVATION_SCHEMA
from flydriver.storage import atomic_replace
from flydriver.track import SHANGHAI_TRACK_ID, Track


@dataclass(frozen=True)
class PPOConfig:
    environments: int = 4
    rollout_steps: int = 256
    batch_size: int = 256
    update_epochs: int = 4
    learning_rate: float = 0.00001
    evaluation_updates: int = 5
    seed: int = 7
    checkpoint_seconds: float = 300.0
    subprocess: bool = True
    curriculum: str = "sections"
    assistance_steps: int = 20000
    clearance_weight: float = 0.0
    anchor_weight: float = 0.0
    initial_stage: int = 0

    def __post_init__(self):
        for name in (
            "environments",
            "rollout_steps",
            "batch_size",
            "update_epochs",
            "evaluation_updates",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"PPO {name} must be a positive integer")
        if not 1 <= self.environments <= 16 or not 2 <= self.rollout_steps <= 2048:
            raise ValueError("PPO supports 1–16 environments and 2–2048 rollout steps")
        if self.batch_size < 2 or self.environments * self.rollout_steps % self.batch_size:
            raise ValueError("PPO batch size must divide the complete rollout and be at least 2")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("PPO learning rate must be finite and positive")
        if not math.isfinite(self.checkpoint_seconds) or not 0 < self.checkpoint_seconds <= 300:
            raise ValueError("PPO checkpoint interval must be in (0, 300] seconds")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("PPO seed must be an integer in [0, 2**32)")
        if self.curriculum not in ("sections", "recovery"):
            raise ValueError("PPO curriculum must be sections or recovery")
        if type(self.assistance_steps) is not int or self.assistance_steps < 0:
            raise ValueError("PPO assistance steps must be a nonnegative integer")
        if not math.isfinite(self.clearance_weight) or self.clearance_weight < 0:
            raise ValueError("PPO clearance weight must be finite and nonnegative")
        if not math.isfinite(self.anchor_weight) or self.anchor_weight < 0:
            raise ValueError("PPO anchor weight must be finite and nonnegative")
        if self.anchor_weight and self.curriculum != "recovery":
            raise ValueError("PPO action anchoring requires the recovery reference bank")
        if type(self.initial_stage) is not int or not 0 <= self.initial_stage < len(LESSONS):
            raise ValueError("PPO initial stage must be an integer from 0 to 3")


def random_state():
    state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": [state[0], state[1].tolist(), state[2], state[3], state[4]],
        "torch": torch.random.get_rng_state().tolist(),
    }


def restore_random_state(state):
    def tuples(value):
        return tuple(map(tuples, value)) if isinstance(value, (list, tuple)) else value

    random.setstate(tuples(state["python"]))
    name, keys, position, gaussian, cached = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, gaussian, cached))
    torch.random.set_rng_state(torch.tensor(state["torch"], dtype=torch.uint8))


def make_workers(config, stage=None, recovery_bank=None):
    stage = config.initial_stage if stage is None else stage
    if config.curriculum == "recovery":
        if recovery_bank is None:
            raise ValueError("Recovery PPO requires its portable starting-state bank")
        validate_recovery_bank(recovery_bank)
    factories = [
        WorkerFactory(
            stage,
            config.seed + index,
            config.subprocess,
            recovery_bank,
            math.ceil(config.assistance_steps / config.environments),
            config.clearance_weight,
        )
        for index in range(config.environments)
    ]
    return (
        SubprocVecEnv(factories, start_method="spawn")
        if config.subprocess
        else DummyVecEnv(factories)
    )


def export_actor(model, path, global_epoch):
    actor = deepcopy(model.policy.actor).eval()
    actor.training_metadata = {
        **model.policy.actor.training_metadata,
        "method": "ppo",
        "track_id": SHANGHAI_TRACK_ID,
        "selected_global_epoch": global_epoch,
        "ppo_timesteps": model.num_timesteps,
        "ppo_optimizer_epochs": model._n_updates,
    }
    actor.save(path)


def save_session(root, model, workers, config, progress):
    """Publish one atomic pointer after all immutable checkpoint files are complete."""
    directory = root / "snapshots" / f"{model.num_timesteps:012d}-{uuid4().hex[:10]}"
    directory.mkdir(parents=True)
    model.save(directory / "model.zip")
    export_actor(model, directory / "actor.pt", progress["global_epochs_trained"])
    state = {
        "config": asdict(config),
        "progress": progress,
        "rng": random_state(),
        "workers": workers.env_method("snapshot"),
        "last_obs": model._last_obs.tolist(),
        "episode_starts": model._last_episode_starts.tolist(),
        "vec_seeds": workers._seeds,
        "vec_options": workers._options,
        "actor_metadata": model.policy.actor.training_metadata,
        "recovery_bank": workers.get_attr("recovery_bank")[0],
    }
    write_report(directory / "state.json", {"track_id": SHANGHAI_TRACK_ID, **state})
    # Hash a portable byte representation: Git text normalization must not invalidate
    # a Windows checkpoint when it is checked out on a different machine.
    state_path = directory / "state.json"
    state_path.write_bytes(state_path.read_bytes().replace(b"\r\n", b"\n"))
    manifest = {
        "version": 1,
        "track_id": SHANGHAI_TRACK_ID,
        "graph_id": load_graph().graph_id,
        "observation_schema": OBSERVATION_SCHEMA,
        "stable_baselines3": sb3.__version__,
        "torch": torch.__version__,
        "snapshot": str(directory.relative_to(root).as_posix()),
        "files": {
            name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in ("model.zip", "actor.pt", "state.json")
        },
    }
    temporary = root / "latest.json.tmp"
    write_report(temporary, manifest)
    atomic_replace(temporary, root / "latest.json")
    return root / "latest.json"


def read_session(pointer):
    pointer = Path(pointer).resolve()
    manifest = json.loads(pointer.read_text(encoding="utf-8"))
    expected = {
        "version": 1,
        "track_id": SHANGHAI_TRACK_ID,
        "graph_id": load_graph().graph_id,
        "observation_schema": OBSERVATION_SCHEMA,
        "stable_baselines3": sb3.__version__,
        "torch": torch.__version__,
    }
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError(
            "PPO checkpoint has incompatible track, graph, sensors or runtime versions"
        )
    directory = (pointer.parent / manifest["snapshot"]).resolve()
    if not directory.is_relative_to(pointer.parent) or set(manifest["files"]) != {
        "model.zip",
        "actor.pt",
        "state.json",
    }:
        raise ValueError("Invalid PPO checkpoint paths")
    for name, digest in manifest["files"].items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"PPO checkpoint hash mismatch for {name}")
    state = json.loads((directory / "state.json").read_text(encoding="utf-8"))
    return directory, state


def restore_session(directory, state, workers, threads):
    model = FlyPPO.load(directory / "model.zip", env=workers, device="cpu", force_reset=False)
    model.training_threads = threads
    observations = []
    for index, worker_state in enumerate(state["workers"]):
        observations.append(workers.env_method("restore", worker_state, indices=index)[0])
    restored_obs = np.asarray(observations, dtype=np.float32)
    if not np.array_equal(restored_obs, np.asarray(state["last_obs"], dtype=np.float32)):
        raise ValueError("PPO restored worker observations do not match the saved actor inputs")
    model._last_obs = restored_obs
    model._last_episode_starts = np.asarray(state["episode_starts"], dtype=bool)
    # Loading SB3 seeds the VecEnv again. Restore pending explicit reset requests too,
    # so a later curriculum transition does not unexpectedly rewind worker randomness.
    workers._seeds = state.get("vec_seeds", [None] * workers.num_envs)
    workers._options = state.get("vec_options", [{} for _ in range(workers.num_envs)])
    model.policy.actor.training_metadata = state["actor_metadata"]
    restore_random_state(state["rng"])
    torch.set_num_threads(threads)
    return model


def assess_sections(actor, stage, stop_requested=None):
    """Deterministic training-curriculum check; never reported as unassisted full laps."""
    env = CurriculumEnv(stage)
    runs = []
    try:
        for gate in range(32):
            observation, _ = env.reset(options={"start_gate": gate, "speed": 7.0})
            done = False
            while not done:
                if stop_requested is not None and stop_requested():
                    raise InterruptedError("Training-curriculum evaluation cancelled")
                with torch.inference_mode():
                    action = actor(torch.from_numpy(observation)).numpy()
                observation, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated
            runs.append(
                {
                    "start_gate": gate,
                    "section_success": info["section_success"],
                    "distance_m": env.reward_high_water,
                    "termination_reason": info["termination_reason"],
                    "cap_interventions": info["cap_interventions"],
                }
            )
    finally:
        env.close()
    return {
        "track_id": SHANGHAI_TRACK_ID,
        "stage": stage,
        "training_assistance": asdict(LESSONS[stage]),
        "section_success_rate": sum(run["section_success"] for run in runs) / len(runs),
        "runs": runs,
    }


def assess_recovery(actor, bank, stage, stop_requested=None):
    """Fixed perturbed real-speed starts with all braking assistance removed."""
    env = CurriculumEnv(stage, recovery_bank=bank, assistance_steps=0)
    runs = []
    try:
        for index in np.linspace(0, len(bank["states"]) - 1, 16).astype(int):
            for direction in (-1, 1):
                observation, _ = env.reset(
                    options={
                        "recovery_index": int(index),
                        "lateral_offset": direction * 0.1,
                        "heading_offset": direction * np.radians(0.25),
                    }
                )
                done = False
                while not done:
                    if stop_requested is not None and stop_requested():
                        raise InterruptedError("Recovery assessment cancelled")
                    with torch.inference_mode():
                        action = actor(torch.from_numpy(observation)).numpy()
                    observation, _, terminated, truncated, info = env.step(action)
                    done = terminated or truncated
                runs.append(
                    {
                        "recovery_index": int(index),
                        "direction": direction,
                        "section_success": info["section_success"],
                        "distance_m": info["reward_distance_m"],
                        "termination_reason": info["termination_reason"],
                        "cap_interventions": info["cap_interventions"],
                    }
                )
    finally:
        env.close()
    return {
        "track_id": SHANGHAI_TRACK_ID,
        "stage": stage,
        "curriculum": "recovery",
        "training_assistance": {"braking": 0, "recovery_starts": True},
        "recovery_bank_sha256": bank["sha256"],
        "section_success_rate": sum(run["section_success"] for run in runs) / len(runs),
        "runs": runs,
    }


class SaveBoundary(BaseCallback):
    def __init__(self, should_stop, seconds):
        super().__init__()
        self.should_stop, self.seconds = should_stop, seconds
        self.started = time.monotonic()
        self.paused = False

    def _on_step(self):
        if self.should_stop() or time.monotonic() - self.started >= self.seconds:
            # SB3 calls us after stepping workers but before assigning its new inputs.
            self.model._last_obs = self.locals["new_obs"].copy()
            self.model._last_episode_starts = self.locals["dones"].copy()
            self.paused = True
            return False
        return True


def train_ppo(
    *,
    timesteps=100_000,
    output=None,
    resume=None,
    config=None,
    cpu_percent=75,
    evaluation_workers=1,
    best_store=None,
    stop_requested=None,
):
    if type(timesteps) is not int or timesteps < 1:
        raise ValueError("PPO additional timesteps must be a positive integer")
    threads = training_thread_count(cpu_percent=cpu_percent)
    if type(evaluation_workers) is not int or not 1 <= evaluation_workers <= threads:
        raise ValueError("Evaluation workers must fit the requested training CPU pool")
    directory = state = None
    if resume is not None:
        if config is not None:
            raise ValueError("Resume restores PPO configuration; do not also pass fresh settings")
        directory, state = read_session(resume)
        config = PPOConfig(**state["config"])
    else:
        config = config or PPOConfig()
    root = Path(output or (Path(resume).resolve().parent if resume else "artifacts/ppo"))
    if resume is None and (root / "latest.json").exists():
        raise ValueError(
            "PPO session already exists; use --resume or choose a new output directory"
        )
    root.mkdir(parents=True, exist_ok=True)
    workers = None
    store = best_store or BestPolicyStore(load_graph())
    stop = [False]
    old_handler = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, lambda *args: stop.__setitem__(0, True))
    started = time.perf_counter()
    try:
        with store.training_session():
            bank = state.get("recovery_bank") if state else None
            if not state and config.curriculum == "recovery":
                bank = build_recovery_bank(
                    store.checkpoint,
                    store.state["evaluation"],
                    lambda: stop[0] or (stop_requested and stop_requested()),
                )
            workers = make_workers(
                config, state["progress"]["stage"] if state else config.initial_stage, bank
            )
            if state:
                model = restore_session(directory, state, workers, threads)
                progress = state["progress"]
                progress["status"] = "running"
                progress["evaluation_workers"] = evaluation_workers
            else:
                initializer = load_driving_controller(
                    store.checkpoint, load_graph(), Track.shanghai()
                )
                torch.set_num_threads(threads)
                model = FlyPPO(
                    FlyActorCritic,
                    workers,
                    learning_rate=config.learning_rate,
                    n_steps=config.rollout_steps,
                    batch_size=config.batch_size,
                    n_epochs=config.update_epochs,
                    gamma=0.995,
                    gae_lambda=0.95,
                    clip_range=0.1,
                    target_kl=0.01,
                    ent_coef=0.001,
                    policy_kwargs={
                        "graph_id": initializer.graph_id,
                        "learn_edge_gains": initializer.edge_log_gain is not None,
                        "readout_hidden": initializer.readout_hidden,
                    },
                    seed=config.seed,
                    device="cpu",
                    verbose=0,
                )
                model.training_threads = threads
                model.policy.actor.load_state_dict(initializer.state_dict())
                model.policy.actor.training_metadata = deepcopy(initializer.training_metadata)
                model.anchor_weight = config.anchor_weight
                if model.anchor_weight:
                    model.anchor_observations = np.asarray(
                        bank["reference_observations"], dtype=np.float32
                    )
                    model.anchor_actions = np.asarray(bank["reference_actions"], dtype=np.float32)
                model._last_obs = workers.reset()
                model._last_episode_starts = np.ones(config.environments, dtype=bool)
                progress = {
                    "track_id": SHANGHAI_TRACK_ID,
                    "stage": config.initial_stage,
                    "evaluation_workers": evaluation_workers,
                    "stage_success_streak": 0,
                    "rollout_updates": 0,
                    "evaluations": [],
                    "status": "running",
                    "global_epochs_trained": store.state["epochs_trained"],
                    "initial_checkpoint_sha256": store.state["checkpoint_sha256"],
                    "initial_evaluation": deepcopy(store.state["evaluation"]),
                    "training_seconds": 0.0,
                    "evaluation_seconds": 0.0,
                    "discarded_partial_rollouts": 0,
                }
                save_session(root, model, workers, config, progress)
            goal = model.num_timesteps + timesteps

            def stop_fn():
                return stop[0] or (stop_requested is not None and stop_requested())

            while model.num_timesteps < goal and not stop_fn():
                callback = SaveBoundary(stop_fn, config.checkpoint_seconds)
                before_epochs = model._n_updates
                tick = time.perf_counter()
                model.learn(
                    total_timesteps=config.environments * config.rollout_steps,
                    reset_num_timesteps=False,
                    callback=callback,
                    log_interval=None,
                )
                progress["training_seconds"] += time.perf_counter() - tick
                if callback.paused:
                    progress["discarded_partial_rollouts"] += 1
                else:
                    progress["rollout_updates"] += 1
                    delta = model._n_updates - before_epochs
                    store.record_epoch(store.state["epochs_trained"] + delta)
                    progress.setdefault("training_history", []).append(
                        {
                            "timesteps": model.num_timesteps,
                            "stage": progress["stage"],
                            "optimizer_epochs": model._n_updates,
                            "metrics": {
                                key: float(value)
                                for key, value in model.logger.name_to_value.items()
                                if key.startswith("train/")
                                and np.ndim(value) == 0
                                and np.isfinite(value)
                            },
                            "mean_recent_episode_return": (
                                float(np.mean([item["r"] for item in model.ep_info_buffer]))
                                if model.ep_info_buffer
                                else None
                            ),
                        }
                    )
                progress["global_epochs_trained"] = store.state["epochs_trained"]
                if (
                    not callback.paused
                    and not stop_fn()
                    and (
                        progress["rollout_updates"] % config.evaluation_updates == 0
                        or model.num_timesteps >= goal
                    )
                ):
                    rng, tick = random_state(), time.perf_counter()
                    torch.set_num_threads(1)
                    try:

                        def evaluation_stop(callback=callback):
                            return (
                                stop_fn()
                                or time.monotonic() - callback.started >= config.checkpoint_seconds
                            )

                        candidate = root / "candidate.pt"
                        export_actor(model, candidate, store.state["epochs_trained"])
                        evaluation = evaluate(
                            load_graph(),
                            candidate,
                            runs=10,
                            max_seconds=600,
                            stop_requested=evaluation_stop,
                            **({"workers": evaluation_workers} if evaluation_workers > 1 else {}),
                        )
                        if progress["stage"] == len(LESSONS) - 1:
                            # Final-stage training is already unassisted full laps.
                            # There is no later curriculum stage to unlock, so reuse
                            # the canonical gate rather than run 32 serial continuations.
                            sections = {
                                "track_id": SHANGHAI_TRACK_ID,
                                "stage": progress["stage"],
                                "task": "canonical_full_laps_reused",
                                "training_assistance": {"braking": 0, "speed_limit_mps": 0},
                                "section_success_rate": evaluation["completion_rate"],
                                "runs": evaluation["runs"],
                            }
                        elif bank:
                            sections = assess_recovery(
                                model.policy.actor.eval(), bank, progress["stage"], evaluation_stop
                            )
                        else:
                            sections = assess_sections(
                                model.policy.actor.eval(), progress["stage"], evaluation_stop
                            )
                        promoted = store.consider(
                            candidate, evaluation, store.state["epochs_trained"]
                        )
                        progress["evaluations"].append(
                            {
                                "timesteps": model.num_timesteps,
                                "global_epoch": store.state["epochs_trained"],
                                "full_laps_unassisted": evaluation,
                                "training_sections": sections,
                                "promoted_to_best": promoted,
                            }
                        )
                        success = sections["section_success_rate"] >= 0.8
                        progress["stage_success_streak"] = (
                            progress["stage_success_streak"] + 1 if success else 0
                        )
                        if progress["stage_success_streak"] >= 2 and progress["stage"] < 3:
                            progress["stage"] += 1
                            progress["stage_success_streak"] = 0
                            workers.env_method("set_stage", progress["stage"])
                            model._last_obs = workers.reset()
                            model._last_episode_starts = np.ones(config.environments, dtype=bool)
                    except InterruptedError:
                        progress["cancelled_evaluations"] = (
                            progress.get("cancelled_evaluations", 0) + 1
                        )
                    finally:
                        restore_random_state(rng)
                        torch.set_num_threads(threads)
                    progress["evaluation_seconds"] += time.perf_counter() - tick
                progress.update(
                    timesteps=model.num_timesteps,
                    optimizer_epochs=model._n_updates,
                    best_saved_global_epoch=store.state["selected_global_epoch"],
                )
                save_session(root, model, workers, config, progress)
                print(
                    f"PPO {model.num_timesteps} steps / {progress['rollout_updates']} updates / "
                    f"stage {progress['stage']} / "
                    f"best epoch {store.state['selected_global_epoch']}",
                    file=sys.stderr,
                    flush=True,
                )
            progress["status"] = "interrupted" if stop_fn() else "budget_complete"
            progress["wall_seconds_this_invocation"] = time.perf_counter() - started
            progress.update(
                timesteps=model.num_timesteps,
                optimizer_epochs=model._n_updates,
                global_epochs_trained=store.state["epochs_trained"],
                best_saved_global_epoch=store.state["selected_global_epoch"],
            )
            save_session(root, model, workers, config, progress)
            write_report(root / "report.json", {"config": asdict(config), **progress})
            return progress
    finally:
        if workers is not None:
            workers.close()
        signal.signal(signal.SIGINT, old_handler)
        torch.set_num_threads(threads)
