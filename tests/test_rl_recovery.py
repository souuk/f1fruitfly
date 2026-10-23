import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from flydriver.best_policy import BestPolicyStore
from flydriver.graph import load_graph
from flydriver.reinforcement import (
    PPOConfig,
    make_workers,
    read_session,
    restore_session,
    save_session,
)
from flydriver.rl_environment import CurriculumEnv
from flydriver.rl_policy import FlyActorCritic, FlyPPO
from flydriver.rl_recovery import bank_digest, build_recovery_bank, validate_recovery_bank
from flydriver.track import SHANGHAI_TRACK_ID


@pytest.fixture(scope="module")
def recovery_bank():
    store = BestPolicyStore(load_graph(), Path("artifacts/test-recovery-unused-best.json"))
    return build_recovery_bank(store.checkpoint, store.state["evaluation"])


def test_bank_retains_real_speed_and_graph_track_weight_identity(recovery_bank):
    validate_recovery_bank(recovery_bank)
    assert len(recovery_bank["states"]) >= 20
    assert max(state["car"]["speed"] for state in recovery_bank["states"]) > 0
    changed = deepcopy(recovery_bank)
    changed["states"][0]["car"]["speed"] += 1
    with pytest.raises(ValueError, match="checksum"):
        validate_recovery_bank(changed)
    changed["sha256"] = bank_digest(changed)
    changed["track_id"] = "another-road"
    with pytest.raises(ValueError, match="track"):
        validate_recovery_bank(changed)


def test_recovery_reset_preserves_high_speed_without_depending_on_bundled_pace(recovery_bank):
    fast = deepcopy(recovery_bank)
    fast["states"][0]["car"]["speed"] = 83.7
    fast["sha256"] = bank_digest(fast)
    env = CurriculumEnv(recovery_bank=fast)
    try:
        env.reset(options={"recovery_index": 0})
        assert env.env.car.speed == 83.7
        assert env.env.action[1] == 0
    finally:
        env.close()


def test_recovery_start_does_not_pay_inherited_distance_or_checkpoints(recovery_bank):
    env = CurriculumEnv(recovery_bank=recovery_bank)
    _, info = env.reset(seed=7, options={"recovery_index": 10})
    assert env.episode_start_distance > 400
    assert env._progress_reward() == (0, 0)
    assert env.env.max_ticks - env.env.ticks == 35 * 120
    _, reward, terminated, truncated, info = env.step([0, 0])
    assert info["training_start_kind"] == "recovery"
    assert info["training_brake_assistance"] == 0 and env.cap_interventions == 0
    assert reward < 2 and info["reward_distance_m"] < 4
    assert not info["section_success"] and not terminated and not truncated
    env.close()


def test_braking_fades_and_recovery_always_uses_the_actors_pedal(recovery_bank):
    env = CurriculumEnv(recovery_bank=recovery_bank, assistance_steps=10)
    for steps, expected in ((0, -1), (5, 0), (10, 1), (30, 1)):
        env.reset(options={"speed": 30})
        env.total_steps = steps
        env.step([0, 1])
        assert env.env.action[1] == expected
    env.total_steps = 0
    env.reset(options={"recovery_index": 10})
    env.step([0, 0.3])
    assert env.env.action[1] == pytest.approx(0.3)
    env.close()


def test_recovery_reset_offsets_preserve_continuity_and_seed(recovery_bank):
    first, second = (CurriculumEnv(recovery_bank=recovery_bank) for _ in range(2))
    options = {"recovery_index": 10, "lateral_offset": 0.1, "heading_offset": 0.004}
    a, _ = first.reset(seed=19, options=options)
    b, _ = second.reset(seed=19, options=options)
    np.testing.assert_array_equal(a, b)
    first.step([0, 0])
    assert first.env.tracker.reason != "discontinuous_motion"
    for _ in range(5):
        np.testing.assert_array_equal(first.reset(seed=7)[0], second.reset(seed=7)[0])
    first.close()
    second.close()


def test_footprint_margin_penalty_is_opt_in_and_leaves_the_observation_unchanged():
    plain, shaped = CurriculumEnv(), CurriculumEnv(clearance_weight=2)
    options = {"speed": 0.0, "lateral_offset": 0.0}
    plain.reset(options=options)
    shaped.reset(options=options)
    # Locate a legal near-edge footprint on the actual current road.
    for offset in np.linspace(1, 15, 141):
        for env in (plain, shaped):
            env.reset(options={})
            env.env.car.x -= np.sin(env.env.car.heading) * offset
            env.env.car.y += np.cos(env.env.car.heading) * offset
        if not plain.env.track.contains_car(plain.env.car.corners()):
            break
        a, b = plain.step([0, 0]), shaped.step([0, 0])
        np.testing.assert_array_equal(a[0], b[0])
        if b[4]["clearance_cost"] > 0:
            assert a[1] - b[1] == pytest.approx(b[4]["clearance_cost"])
            break
    else:
        pytest.fail("No near-edge state measured")
    assert b[4]["clearance_cost"] > 0
    plain.close()
    shaped.close()


def test_recovery_resume_preserves_next_update_fade_and_reset_distribution(tmp_path, recovery_bank):
    config = PPOConfig(
        environments=1,
        rollout_steps=8,
        batch_size=8,
        update_epochs=1,
        subprocess=False,
        curriculum="recovery",
        assistance_steps=16,
        anchor_weight=0.1,
    )
    workers = make_workers(config, recovery_bank=recovery_bank)
    restored_workers = None
    try:
        model = FlyPPO(
            FlyActorCritic,
            workers,
            n_steps=8,
            batch_size=8,
            n_epochs=1,
            seed=7,
            policy_kwargs={"learn_edge_gains": True, "readout_hidden": 128},
        )
        model.learn(8)
        model.anchor_weight = config.anchor_weight
        model.anchor_observations = np.asarray(
            recovery_bank["reference_observations"], dtype=np.float32
        )
        model.anchor_actions = np.asarray(recovery_bank["reference_actions"], dtype=np.float32)
        progress = {"track_id": SHANGHAI_TRACK_ID, "global_epochs_trained": 5000, "stage": 0}
        pointer = save_session(tmp_path, model, workers, config, progress)
        model.learn(8, reset_num_timesteps=False)
        expected = {key: value.clone() for key, value in model.policy.state_dict().items()}
        expected_workers = workers.env_method("snapshot")
        directory, state = read_session(pointer)
        assert json.loads(json.dumps(state["recovery_bank"])) == recovery_bank
        restored_workers = make_workers(config, recovery_bank=state["recovery_bank"])
        restored = restore_session(directory, state, restored_workers, 1)
        assert restored.anchor_weight == config.anchor_weight
        restored.learn(8, reset_num_timesteps=False)
        assert np.isfinite(restored.logger.name_to_value["train/reference_action_kl"])
        assert not restored.policy.optimizer._optimizer_step_pre_hooks
        for key, value in restored.policy.state_dict().items():
            torch.testing.assert_close(value, expected[key], rtol=0, atol=0)
        assert restored_workers.env_method("snapshot") == expected_workers
        np.testing.assert_array_equal(workers.reset(), restored_workers.reset())
    finally:
        workers.close()
        if restored_workers is not None:
            restored_workers.close()


def test_legacy_configuration_keeps_the_original_sections_mode():
    assert PPOConfig(**{"seed": 7}).curriculum == "sections"
    with pytest.raises(ValueError, match="bank"):
        make_workers(PPOConfig(curriculum="recovery"))
