import json
import signal
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from flydriver.best_policy import BestPolicyStore
from flydriver.controller import FlyController
from flydriver.graph import load_graph
from flydriver.learning import rollout
from flydriver.reinforcement import (
    PPOConfig,
    SaveBoundary,
    export_actor,
    make_workers,
    read_session,
    restore_session,
    save_session,
    train_ppo,
)
from flydriver.rl_environment import LESSONS, CurriculumEnv
from flydriver.rl_policy import FlyActorCritic, FlyPPO
from flydriver.track import SHANGHAI_TRACK_ID


@pytest.mark.parametrize(
    "options",
    [
        {"environments": 0},
        {"rollout_steps": 1},
        {"batch_size": 3},
        {"update_epochs": 0},
        {"learning_rate": float("nan")},
        {"evaluation_updates": 0},
        {"seed": -1},
        {"checkpoint_seconds": 301},
        {"initial_stage": -1},
        {"initial_stage": 4},
        {"initial_stage": True},
    ],
)
def test_invalid_ppo_settings_fail_before_workers_start(options):
    with pytest.raises(ValueError):
        PPOConfig(**options)


def test_reward_pays_new_high_water_once_and_never_rewards_invalid_motion():
    env = CurriculumEnv()
    env.reset(options={})
    env.env.tracker.high_water = 0.01
    env.env.tracker.passed = 1
    first, gained = env._progress_reward()
    assert gained == pytest.approx(54.51)
    assert first == pytest.approx(5.451 + 0.5)
    assert env._progress_reward() == (0, 0)
    env.env.tracker.high_water = 0.005
    assert env._progress_reward() == (0, 0)
    env.env.tracker.high_water = 0.01
    assert env._progress_reward() == (0, 0)
    env.env.tracker.high_water = 0.03
    env.env.tracker.passed = 3
    env.env.tracker.invalidate("missed_checkpoint")
    assert env._progress_reward() == (0, 0)
    env.close()


def test_training_cap_does_not_change_standard_env_or_create_a_lap_record():
    env = CurriculumEnv()
    observation, _ = env.reset(options={"speed": 30})
    assert observation.shape == (20,)
    _, _, _, _, info = env.step([0, 1])
    assert env.env.action[1] == -1 and info["cap_interventions"] == 1
    assert not info["lap_complete"] and info["lap_time"] is None
    env.set_stage(len(LESSONS) - 1)
    env.reset(options={"speed": 30})
    env.step([0, 1])
    assert env.env.action[1] == 1 and env.cap_interventions == 0
    env.close()


def test_stationary_training_stops_and_costs_reward_instead_of_farming_survival():
    env = CurriculumEnv()
    env.reset(options={})
    total = 0
    for _ in range(300):
        _, reward, terminated, truncated, info = env.step([0, 0])
        total += reward
    assert truncated and not terminated
    assert info["termination_reason"] == "training_stall"
    assert not info["section_success"] and total < -2
    env.close()


def test_worker_snapshot_restores_the_exact_next_transition_and_reset_randomness():
    first, second = CurriculumEnv(seed=7), CurriculumEnv(seed=99)
    first.reset()
    second.reset()
    for _ in range(7):
        first.step([0, 0.2])
    state = json.loads(json.dumps(first.snapshot()))
    second.restore(state)
    for _ in range(8):
        a, b = first.step([0.01, 0.3]), second.step([0.01, 0.3])
        np.testing.assert_array_equal(a[0], b[0])
        assert a[1:] == b[1:]
    np.testing.assert_array_equal(first.reset()[0], second.reset()[0])
    first.close()
    second.close()


def make_test_model():
    config = PPOConfig(
        environments=1, rollout_steps=8, batch_size=8, update_epochs=1, subprocess=False
    )
    workers = make_workers(config)
    model = FlyPPO(
        FlyActorCritic,
        workers,
        n_steps=8,
        batch_size=8,
        n_epochs=1,
        learning_rate=0.00001,
        seed=7,
        device="cpu",
        policy_kwargs={"learn_edge_gains": True, "readout_hidden": 128},
    )
    initial = FlyController.load(Path("src/flydriver/assets/imitation.pt"), load_graph())
    model.policy.actor.load_state_dict(initial.state_dict())
    model.policy.actor.training_metadata = deepcopy(initial.training_metadata)
    return config, workers, model, initial


def test_ppo_initialization_and_actor_export_preserve_actions_and_biological_wiring(tmp_path):
    _, workers, model, initial = make_test_model()
    try:
        observations = np.random.default_rng(9).uniform(0, 1, (8, 20)).astype(np.float32)
        with torch.inference_mode():
            expected = initial(torch.from_numpy(observations)).numpy()
        np.testing.assert_array_equal(model.predict(observations, deterministic=True)[0], expected)
        export_actor(model, tmp_path / "actor.pt", 4110)
        restored = FlyController.load(tmp_path / "actor.pt", load_graph())
        with torch.inference_mode():
            np.testing.assert_array_equal(
                restored(torch.from_numpy(observations)).numpy(), expected
            )
        torch.testing.assert_close(restored.adjacency, initial.adjacency, rtol=0, atol=0)
        model.learn(8)
        assert any(
            not torch.equal(value, initial.state_dict()[key])
            for key, value in model.policy.actor.state_dict().items()
            if key != "adjacency"
        )
        torch.testing.assert_close(model.policy.actor.adjacency, initial.adjacency, rtol=0, atol=0)
    finally:
        workers.close()


def test_resume_reproduces_an_uninterrupted_next_update_including_optimizer_and_rng(tmp_path):
    config, workers, model, _ = make_test_model()
    restored_workers = None
    try:
        model.learn(8)
        progress = {"track_id": SHANGHAI_TRACK_ID, "global_epochs_trained": 4111, "stage": 0}
        pointer = save_session(tmp_path, model, workers, config, progress)
        archived = tmp_path / json.loads(pointer.read_text())["snapshot"] / "state.json"
        assert b"\r\n" not in archived.read_bytes()
        model.learn(8, reset_num_timesteps=False)
        expected = {key: value.clone() for key, value in model.policy.state_dict().items()}
        expected_workers = workers.env_method("snapshot")
        directory, state = read_session(pointer)
        restored_workers = make_workers(config)
        restored = restore_session(directory, state, restored_workers, 1)
        restored.learn(8, reset_num_timesteps=False)
        assert restored.num_timesteps == model.num_timesteps == 16
        assert restored._n_updates == model._n_updates == 2
        for key, value in restored.policy.state_dict().items():
            torch.testing.assert_close(value, expected[key], rtol=0, atol=0)
        assert restored_workers.env_method("snapshot") == expected_workers
        # Corruption must be detected before SB3 loads any saved model objects.
        with (directory / "model.zip").open("ab") as stream:
            stream.write(b"corrupt")
        with pytest.raises(ValueError, match="hash"):
            read_session(pointer)
    finally:
        workers.close()
        if restored_workers is not None:
            restored_workers.close()


def test_cancelled_evaluation_cannot_produce_a_partial_valid_score():
    from flydriver.environment import DrivingEnv

    env = DrivingEnv()
    try:
        with pytest.raises(InterruptedError, match="no partial score"):
            rollout(env, lambda obs: [0, 1], {}, stop_requested=lambda: True)
    finally:
        env.close()


def test_resume_preserves_pending_vector_reset_seed_and_start_options(tmp_path):
    config, workers, model, _ = make_test_model()
    restored_workers = None
    try:
        model.learn(8)
        workers.seed(137)
        workers.set_options({"start_gate": 4, "speed": 7.0})
        progress = {"track_id": SHANGHAI_TRACK_ID, "global_epochs_trained": 4111, "stage": 0}
        pointer = save_session(tmp_path, model, workers, config, progress)
        expected = workers.reset()
        directory, state = read_session(pointer)
        restored_workers = make_workers(config)
        restore_session(directory, state, restored_workers, 1)
        np.testing.assert_array_equal(restored_workers.reset(), expected)
        assert restored_workers.env_method("snapshot") == workers.env_method("snapshot")
    finally:
        workers.close()
        if restored_workers is not None:
            restored_workers.close()


@pytest.mark.parametrize("evaluation_workers", [1, 2])
@pytest.mark.parametrize("initial_stage", [0, 3])
def test_cooperative_interrupt_saves_and_resumes_without_resetting_best_or_epoch_ledger(
    tmp_path, monkeypatch, evaluation_workers, initial_stage
):
    from flydriver import reinforcement, resources

    # Evaluation is mocked here; make the lifecycle's CPU budget independent of the host.
    monkeypatch.setattr(resources, "available_cpu_count", lambda: 4)

    # Keep this lifecycle test bounded; real full-lap evaluation is exercised by the run.
    monkeypatch.setattr(
        reinforcement,
        "assess_sections",
        lambda *a, **kw: {"section_success_rate": 0.0},
    )

    def cancelled(*args, **kwargs):
        assert kwargs.get("workers", 1) == evaluation_workers
        raise InterruptedError("bounded lifecycle test")

    monkeypatch.setattr(reinforcement, "evaluate", cancelled)
    config = PPOConfig(
        environments=1,
        rollout_steps=8,
        batch_size=8,
        update_epochs=1,
        subprocess=False,
        initial_stage=initial_stage,
    )
    store = BestPolicyStore(load_graph(), tmp_path / "best.json")
    before_epoch, before_digest = store.state["epochs_trained"], store.state["checkpoint_sha256"]
    original = SaveBoundary._on_step

    def stop_on_second_step(callback):
        if callback.n_calls == 2:
            signal.raise_signal(signal.SIGINT)
        return original(callback)

    monkeypatch.setattr(SaveBoundary, "_on_step", stop_on_second_step)
    result = train_ppo(
        output=tmp_path / "run",
        timesteps=8,
        config=config,
        best_store=store,
        cpu_percent=1 if evaluation_workers == 1 else 50,
        evaluation_workers=evaluation_workers,
    )
    assert result["status"] == "interrupted"
    assert result["timesteps"] == 2 and result["optimizer_epochs"] == 0
    assert result["discarded_partial_rollouts"] == 1
    assert result["global_epochs_trained"] == before_epoch
    assert result["stage"] == initial_stage
    _, saved = read_session(tmp_path / "run/latest.json")
    assert saved["config"]["initial_stage"] == initial_stage
    assert saved["workers"][0]["stage"] == initial_stage
    monkeypatch.setattr(SaveBoundary, "_on_step", original)
    result = train_ppo(
        resume=tmp_path / "run/latest.json",
        timesteps=8,
        best_store=store,
        cpu_percent=1 if evaluation_workers == 1 else 50,
        evaluation_workers=evaluation_workers,
    )
    assert result["status"] == "budget_complete" and result["timesteps"] == 10
    assert result["global_epochs_trained"] == before_epoch + 1
    assert store.state["checkpoint_sha256"] == before_digest
    assert result["evaluation_workers"] == evaluation_workers
    assert result["stage"] == initial_stage


@pytest.mark.parametrize("workers", [0, True, 1.5, 2])
def test_ppo_rejects_evaluation_workers_outside_training_pool_before_writing(tmp_path, workers):
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="Evaluation workers"):
        train_ppo(timesteps=1, output=output, cpu_percent=1, evaluation_workers=workers)
    assert not output.exists()


def test_ppo_honors_half_share_on_two_available_cpus(tmp_path, monkeypatch):
    from flydriver import resources

    monkeypatch.setattr(resources, "available_cpu_count", lambda: 2)
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="Evaluation workers"):
        train_ppo(timesteps=1, output=output, cpu_percent=50, evaluation_workers=2)
    assert not output.exists()


def test_final_stage_uses_full_lap_gate_without_a_second_curriculum_assessment(
    tmp_path, monkeypatch
):
    import hashlib

    from flydriver import reinforcement

    store = BestPolicyStore(load_graph(), tmp_path / "best.json")

    def evaluate_candidate(graph, checkpoint, **kwargs):
        result = deepcopy(store.state["evaluation"])
        result["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        return result

    def unexpected_assessment(*args, **kwargs):
        pytest.fail("The final-stage full-lap gate already measures curriculum completion")

    monkeypatch.setattr(reinforcement, "evaluate", evaluate_candidate)
    monkeypatch.setattr(reinforcement, "assess_sections", unexpected_assessment)
    monkeypatch.setattr(reinforcement, "assess_recovery", unexpected_assessment)
    result = train_ppo(
        output=tmp_path / "full-laps",
        timesteps=8,
        best_store=store,
        cpu_percent=1,
        config=PPOConfig(
            environments=1,
            rollout_steps=8,
            batch_size=8,
            update_epochs=1,
            subprocess=False,
            initial_stage=3,
        ),
    )
    assert result["status"] == "budget_complete"
    gate = result["evaluations"][0]
    assert gate["training_sections"]["task"] == "canonical_full_laps_reused"
    assert gate["training_sections"]["runs"] == gate["full_laps_unassisted"]["runs"]
    assert gate["training_sections"]["section_success_rate"] == 1
