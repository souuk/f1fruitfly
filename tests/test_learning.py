import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from flydriver.controller import FlyController
from flydriver.environment import DrivingEnv
from flydriver.learning import (
    DATA_VERSION,
    collect_demonstrations,
    evaluate,
    full_lap_starts,
    load_demonstrations,
    load_policy_and_track,
    mirror_driving_samples,
    rollout,
    track_id,
    train_imitation,
    write_report,
)
from flydriver.sensing import OBSERVATION_SCHEMA
from flydriver.teacher import TeacherDriver
from flydriver.track import SHANGHAI_TRACK_ID, Track


@pytest.fixture
def demonstrations(tmp_path, small_graph):
    rng = np.random.default_rng(37)
    observations = rng.uniform(0, 1, (128, 20)).astype(np.float32)
    actions = np.tile([0.15, 0.4], (128, 1)).astype(np.float32)
    episodes = np.repeat(np.arange(4), 32)
    metadata = {
        "data_version": DATA_VERSION,
        "graph_id": small_graph.graph_id,
        "track_id": track_id(Track.shanghai()),
        "observation_schema": OBSERVATION_SCHEMA,
    }
    path = tmp_path / "demos.npz"
    np.savez(
        path,
        observations=observations,
        actions=actions,
        episodes=episodes,
        metadata=json.dumps(metadata),
    )
    return path


def test_training_learns_and_preserves_graph_and_episode_split(
    demonstrations, small_graph, tmp_path
):
    path = tmp_path / "policy.pt"
    result = train_imitation(demonstrations, path, small_graph, epochs=40, batch_size=32)
    assert result["best_validation_weighted_mse"] < result["initial_validation_weighted_mse"] / 3
    assert result["train_samples"] == 96
    assert result["validation_samples"] == 32
    assert len(result["validation_episode_ids"]) == 1
    restored = FlyController.load(path, small_graph)
    np.testing.assert_array_equal(restored.adjacency.numpy(), small_graph.adjacency())
    assert restored.training_metadata["selected_epoch"] == result["best_epoch"]
    second = tmp_path / "second.pt"
    train_imitation(demonstrations, second, small_graph, epochs=40, batch_size=32)
    for key, value in FlyController.load(second, small_graph).state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[key], rtol=0, atol=0)


@pytest.mark.parametrize("corrupt_hash", [False, True])
def test_archive_preserves_checked_rejected_candidates_and_requires_measured_bytes(
    demonstrations, small_graph, tmp_path, monkeypatch, corrupt_hash
):
    from flydriver import learning

    distances = iter((100, 50))

    def measured(graph, path, **kwargs):
        return {
            "track_id": SHANGHAI_TRACK_ID,
            "completion_rate": 0,
            "mean_route_distance_reached_m": next(distances),
            "median_valid_lap_time_seconds": None,
            "checkpoint_sha256": "0" * 64
            if corrupt_hash
            else hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    monkeypatch.setattr(learning, "evaluate", measured)
    archive = tmp_path / "checked"
    options = {
        "epochs": 2,
        "driving_selection": True,
        "evaluation_interval": 1,
        "evaluation_archive": archive,
    }
    if corrupt_hash:
        with pytest.raises(ValueError, match="changed before archival"):
            train_imitation(demonstrations, tmp_path / "policy.pt", small_graph, **options)
        assert not list(archive.glob("*.pt"))
    else:
        report = train_imitation(demonstrations, tmp_path / "policy.pt", small_graph, **options)
        assert report["selected_epoch"] == 1
        assert len(list(archive.glob("*.pt"))) == 2
        for row in report["driving_selection_history"]:
            path = Path(row["checkpoint_path"])
            assert (
                hashlib.sha256(path.read_bytes()).hexdigest()
                == row["evaluation"]["checkpoint_sha256"]
            )
            assert (
                FlyController.load(path, small_graph).training_metadata["selected_epoch"]
                == row["epoch"]
            )


@pytest.mark.parametrize("mix", [0.0, 0.2, 1.0])
def test_teacher_mix_uses_frozen_initial_actions_but_validation_stays_teacher_only(
    demonstrations, small_graph, tmp_path, monkeypatch, mix
):
    from flydriver import learning

    controller = FlyController(small_graph)
    controller.training_metadata["track_id"] = SHANGHAI_TRACK_ID
    source = tmp_path / "initial.pt"
    controller.save(source)
    source_bytes = source.read_bytes()
    # Freeze updates to inspect the actual training objective without optimizer effects.
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *args, **kwargs: None)
    output = tmp_path / "mixed.pt"
    result = learning.train_imitation(
        demonstrations,
        output,
        small_graph,
        epochs=1,
        batch_size=32,
        initial_checkpoint=source,
        teacher_mix=mix,
    )
    obs, actions, episodes, _ = load_demonstrations(demonstrations, small_graph)
    validation = np.isin(episodes, result["validation_episode_ids"])
    with torch.inference_mode():
        prediction = controller(torch.from_numpy(obs))
        errors = (prediction - torch.from_numpy(actions)).square() * torch.tensor([16.0, 1.0])
    expected_training_loss = float(errors[~validation].mean()) * mix**2
    expected_validation_loss = float(errors[validation].mean())
    assert result["history"][0]["train_weighted_mse"] == pytest.approx(
        expected_training_loss, abs=2e-7
    )
    assert result["best_validation_weighted_mse"] == pytest.approx(
        expected_validation_loss, abs=2e-7
    )
    assert result["teacher_mix"] == mix
    restored = FlyController.load(output, small_graph)
    assert restored.training_metadata["teacher_mix"] == mix
    assert source.read_bytes() == source_bytes


@pytest.mark.parametrize("mix", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_teacher_mix_fails_before_training(demonstrations, small_graph, tmp_path, mix):
    with pytest.raises(ValueError, match="Teacher mix"):
        train_imitation(demonstrations, tmp_path / "bad.pt", small_graph, teacher_mix=mix)


@pytest.mark.parametrize("seconds", [0, -1, float("nan"), float("inf"), 601])
def test_policy_collection_duration_rejects_invalid_limits(small_graph, tmp_path, seconds):
    with pytest.raises(ValueError, match="collection duration"):
        collect_demonstrations(tmp_path / "bad.npz", small_graph, policy_lap_seconds=seconds)


@pytest.mark.parametrize("seconds,expected", [(0.001, 2), (200, 6001), (201, 6002)])
def test_policy_collection_can_reach_states_after_200_seconds(
    small_graph, tmp_path, monkeypatch, seconds, expected
):
    from flydriver import learning
    from flydriver.teacher import TeacherConfig

    class FakeEnv:
        def __init__(self, track):
            self.track = track
            self.episode = -1
            self.car = None

        def reset(self, options):
            self.episode += 1
            self.steps = 0
            return np.zeros(20, dtype=np.float32), {}

        def step(self, action):
            self.steps += 1
            complete = self.episode == 0
            done = complete or self.steps > 6000
            info = {
                "lap_complete": complete,
                "lap_valid": True,
                "termination_reason": "off_track" if done and not complete else None,
                "lap_time": 1 if complete else None,
            }
            return np.zeros(20, dtype=np.float32), 0, done, False, info

        def close(self):
            pass

    class FakeTeacher:
        def __init__(self, track, config):
            self.config = config

        def action(self, car):
            return np.zeros(2, dtype=np.float32)

    monkeypatch.setattr(learning, "DrivingEnv", FakeEnv)
    monkeypatch.setattr(learning, "TeacherDriver", FakeTeacher)
    monkeypatch.setattr(
        learning, "load_driving_controller", lambda *args: lambda obs: torch.zeros(2)
    )
    checkpoint = tmp_path / "parent.pt"
    checkpoint.write_bytes(b"fixture")
    result = collect_demonstrations(
        tmp_path / "data.npz",
        small_graph,
        laps=1,
        sections=0,
        policy_laps=1,
        policy_lap_seconds=seconds,
        rollout_checkpoint=checkpoint,
        teacher_config=TeacherConfig(max_speed=15),
    )
    assert result["samples"] == expected
    assert result["policy_lap_seconds"] == seconds


def test_teacher_blend_requires_an_existing_fly(demonstrations, small_graph, tmp_path):
    with pytest.raises(ValueError, match="initial checkpoint"):
        train_imitation(demonstrations, tmp_path / "bad.pt", small_graph, teacher_mix=0.2)


def test_logit_loss_supplies_a_gradient_for_saturated_wrong_actions(
    demonstrations, small_graph, tmp_path, monkeypatch
):
    parent = FlyController(small_graph)
    with torch.no_grad():
        parent.readout.weight.zero_()
        parent.readout.bias.fill_(8)
    parent.training_metadata["track_id"] = SHANGHAI_TRACK_ID
    source = tmp_path / "saturated.pt"
    parent.save(source)
    gradients = []

    def capture(optimizer, *args, **kwargs):
        gradients.append(float(optimizer.param_groups[0]["params"][-1].grad.abs().max()))

    monkeypatch.setattr(torch.optim.Adam, "step", capture)
    peaks = []
    for space in ("actions", "logits"):
        gradients.clear()
        result = train_imitation(
            demonstrations,
            tmp_path / f"{space}.pt",
            small_graph,
            initial_checkpoint=source,
            epochs=1,
            batch_size=32,
            loss_space=space,
        )
        assert result["training_loss_space"] == space
        peaks.append(max(gradients))
    assert peaks[1] > 1000 * peaks[0]


@pytest.mark.parametrize("change", ["schema", "track", "nan", "actions", "episode", "shape"])
def test_demonstration_validation(demonstrations, small_graph, change):
    with np.load(demonstrations) as data:
        arrays = {key: data[key].copy() for key in data.files}
    metadata = json.loads(str(arrays["metadata"]))
    if change == "schema":
        metadata["observation_schema"] = "old"
    elif change == "track":
        metadata["track_id"] = "other"
    elif change == "nan":
        arrays["observations"][0, 0] = np.nan
    elif change == "actions":
        arrays["actions"][0, 0] = 2
    elif change == "episode":
        arrays["episodes"][:] = 0
    else:
        arrays["actions"] = arrays["actions"][:, :1]
    arrays["metadata"] = json.dumps(metadata)
    np.savez(demonstrations, **arrays)
    with pytest.raises(ValueError):
        load_demonstrations(demonstrations, small_graph)


def test_learned_evaluation_never_calls_teacher(monkeypatch, tmp_path, small_graph):
    def forbidden(*args, **kwargs):
        raise AssertionError("Teacher accessed during learned evaluation")

    monkeypatch.setattr(TeacherDriver, "action", forbidden)
    from flydriver.racing import RacingTeacher

    monkeypatch.setattr(RacingTeacher, "action", forbidden)
    model = FlyController(small_graph)
    model.training_metadata["track_id"] = track_id(Track.shanghai())
    path = tmp_path / "policy.pt"
    model.save(path)
    result = evaluate(small_graph, path, runs=2, max_seconds=0.1)
    assert result["completion_rate"] == 0
    assert result["valid_lap_times_seconds"] == []
    assert result["driver"] == "learned_sensor_only"
    assert all(run["termination_reason"] == "time_limit" for run in result["runs"])


def test_evaluation_rejects_wrong_track(tmp_path, small_graph):
    model = FlyController(small_graph)
    model.training_metadata["track_id"] = "other"
    path = tmp_path / "policy.pt"
    model.save(path)
    with pytest.raises(ValueError, match="track"):
        evaluate(small_graph, path, runs=1)


@pytest.mark.parametrize(
    "report",
    [
        {"track_id": "retired", "peak_speed_kmh": 250},
        {"track_id": SHANGHAI_TRACK_ID, "runs": [{"track_id": "retired"}]},
        {"runs": [{"lap_time_seconds": 138}]},
    ],
)
def test_reports_reject_unidentified_or_other_track_metrics(tmp_path, report):
    path = tmp_path / "report.json"
    with pytest.raises(ValueError, match="updated Shanghai"):
        write_report(path, report)
    assert not path.exists()


@pytest.mark.parametrize("explicit_track", [False, True])
def test_retired_track_policy_is_rejected(tmp_path, small_graph, explicit_track):
    model = FlyController(small_graph)
    model.training_metadata["track_id"] = (
        "8fc9f5b784db337fb02348b70b3e71dab293758db7e6018b0514471719780b1b"
    )
    path = tmp_path / "retired.pt"
    model.save(path)
    with pytest.raises(ValueError, match="updated Shanghai"):
        load_policy_and_track(path, small_graph, Track.shanghai() if explicit_track else None)


def test_training_rejects_an_initializer_from_another_track(demonstrations, tmp_path, small_graph):
    model = FlyController(small_graph)
    model.training_metadata["track_id"] = "different-training-track"
    source = tmp_path / "source.pt"
    model.save(source)
    output = tmp_path / "transfer.pt"
    with pytest.raises(ValueError, match="track"):
        train_imitation(demonstrations, output, small_graph, epochs=1, initial_checkpoint=source)
    assert not output.exists()


@pytest.mark.parametrize("operation", ["evaluate", "collect", "train", "rollout"])
def test_driving_measurements_cannot_use_a_different_road(
    operation, demonstrations, tmp_path, small_graph
):
    current = Track.shanghai()
    other = Track(current.center * 1.01, half_widths=current.half_widths)
    output = tmp_path / "output.npz"
    with pytest.raises(ValueError, match="updated Shanghai"):
        if operation == "evaluate":
            evaluate(small_graph, None, teacher=True, track=other)
        elif operation == "collect":
            collect_demonstrations(output, small_graph, track=other)
        elif operation == "train":
            train_imitation(demonstrations, output, small_graph, epochs=1, track=other)
        else:
            rollout(DrivingEnv(track=other), lambda obs: [0, 0], {}, seconds=0.1)
    assert not output.exists()


def test_standing_still_cannot_pass_a_section():
    result = rollout(DrivingEnv(), lambda observation: [0, 0], {}, seconds=1)
    assert result["section_survived"]
    assert not result["section_passed"]
    assert result["route_distance_reached_m"] == 0
    assert result["mean_speed_kmh"] == result["peak_speed_kmh"] == 0
    assert result["seconds_within_245_to_255_kmh"] == 0
    assert result["track_id"] == SHANGHAI_TRACK_ID


def test_driving_selection_keeps_completion_ahead_of_prediction_loss(
    demonstrations, small_graph, tmp_path, monkeypatch
):
    from flydriver import learning

    reports = iter(
        [
            {
                "completion_rate": 1.0,
                "median_valid_lap_time_seconds": 120.0,
                "mean_route_distance_reached_m": 5451.0,
            },
            {
                "completion_rate": 0.0,
                "median_valid_lap_time_seconds": None,
                "mean_route_distance_reached_m": 2000.0,
            },
        ]
    )
    monkeypatch.setattr(learning, "evaluate", lambda *args, **kwargs: next(reports))
    output = tmp_path / "driving.pt"
    result = train_imitation(
        demonstrations, output, small_graph, epochs=2, driving_selection=True, evaluation_interval=1
    )
    assert result["selected_epoch"] == 1
    assert result["selection_method"] == "development_laps"
    assert FlyController.load(output, small_graph).training_metadata["selected_epoch"] == 1
    assert len(result["driving_selection_history"]) == 2


def test_reflection_preserves_physical_sensor_and_action_parity():
    observations = np.arange(40, dtype=np.float32).reshape(2, 20) / 40
    actions = np.array([[0.2, 0.7], [-0.4, -0.8]], dtype=np.float32)
    reflected_obs, reflected_actions = mirror_driving_samples(observations, actions)
    np.testing.assert_array_equal(reflected_obs[:, :17], observations[:, :17][:, ::-1])
    np.testing.assert_array_equal(reflected_obs[:, 17], observations[:, 17])
    np.testing.assert_array_equal(reflected_obs[:, 18:], -observations[:, 18:])
    np.testing.assert_array_equal(reflected_actions[:, 0], -actions[:, 0])
    np.testing.assert_array_equal(reflected_actions[:, 1], actions[:, 1])
    restored_obs, restored_actions = mirror_driving_samples(reflected_obs, reflected_actions)
    np.testing.assert_array_equal(restored_obs, observations)
    np.testing.assert_array_equal(restored_actions, actions)


def test_headless_training_reports_every_epoch(demonstrations, small_graph, tmp_path, capsys):
    train_imitation(demonstrations, tmp_path / "progress.pt", small_graph, epochs=3)
    progress = capsys.readouterr().err
    assert "Headless fly training" in progress
    for epoch in range(1, 4):
        assert f"Epoch {epoch}/3:" in progress
    assert "train loss" in progress and "validation loss" in progress


@pytest.mark.parametrize("evaluation_fails", [False, True])
@pytest.mark.parametrize("workers", [1, 2])
def test_driving_checks_restore_the_requested_training_threads(
    demonstrations, small_graph, tmp_path, monkeypatch, evaluation_fails, workers
):
    from flydriver import learning, resources

    monkeypatch.setattr(resources, "available_cpu_count", lambda: 16)
    seen = []
    forward = FlyController.forward

    def observe_threads(model, observations):
        seen.append(torch.get_num_threads())
        return forward(model, observations)

    def driving_check(*args, **kwargs):
        assert kwargs.get("workers", 1) == workers
        torch.set_num_threads(1)
        if evaluation_fails:
            raise RuntimeError("Interrupted driving check")
        return {
            "completion_rate": 0.0,
            "median_valid_lap_time_seconds": None,
            "mean_route_distance_reached_m": 100.0,
        }

    monkeypatch.setattr(FlyController, "forward", observe_threads)
    monkeypatch.setattr(learning, "evaluate", driving_check)
    original_threads = torch.get_num_threads()
    try:
        if evaluation_fails:
            with pytest.raises(RuntimeError, match="Interrupted"):
                train_imitation(
                    demonstrations,
                    tmp_path / "threads.pt",
                    small_graph,
                    epochs=2,
                    threads=2,
                    driving_selection=True,
                    evaluation_interval=1,
                    evaluation_workers=workers,
                )
        else:
            result = train_imitation(
                demonstrations,
                tmp_path / "threads.pt",
                small_graph,
                epochs=2,
                threads=2,
                driving_selection=True,
                evaluation_interval=1,
                evaluation_workers=workers,
            )
            assert result["threads"] == 2
            assert result["evaluation_workers"] == workers
            assert (
                FlyController.load(tmp_path / "threads.pt", small_graph).training_metadata[
                    "threads"
                ]
                == 2
            )
        assert torch.get_num_threads() == 2
        assert seen and set(seen) == {2}
    finally:
        torch.set_num_threads(original_threads)


def test_reflection_augments_training_without_copying_held_out_episodes(
    demonstrations, small_graph, tmp_path
):
    result = train_imitation(
        demonstrations, tmp_path / "mirror.pt", small_graph, epochs=1, mirror_augmentation=True
    )
    assert result["original_train_samples"] == 96
    assert result["train_samples"] == 192
    assert result["validation_samples"] == 32
    assert result["mirror_augmentation"]


@pytest.mark.parametrize("widths", [(0, 0), (64, 128)])
def test_fine_tuning_preserves_initial_runtime_predictions(
    demonstrations, small_graph, tmp_path, widths
):
    source = tmp_path / "source.pt"
    controller = FlyController(small_graph, readout_hidden=widths[0])
    controller.training_metadata["track_id"] = track_id(Track.shanghai())
    controller.save(source)
    result = train_imitation(
        demonstrations,
        tmp_path / "tuned.pt",
        small_graph,
        epochs=1,
        initial_checkpoint=source,
        readout_hidden=widths[1],
    )
    observations, actions, episodes, _ = load_demonstrations(demonstrations, small_graph)
    selected = np.isin(episodes, result["validation_episode_ids"])
    with torch.no_grad():
        expected = (
            (
                controller(torch.from_numpy(observations[selected]))
                - torch.from_numpy(actions[selected])
            )
            .square()
            .mean()
        )
    assert result["initial_validation_mse"] == pytest.approx(float(expected), abs=1e-7)
    assert result["initial_checkpoint_sha256"] is not None


@pytest.mark.parametrize("probability", [-0.1, 1.1, float("nan"), 0.5])
def test_invalid_mixed_rollouts_fail_before_collection(probability, small_graph, tmp_path):
    with pytest.raises(ValueError, match="probability|checkpoint"):
        collect_demonstrations(tmp_path / "data.npz", small_graph, policy_probability=probability)


def test_high_speed_start_retains_the_sensor_contract():
    env = DrivingEnv()
    obs, _ = env.reset(options={"speed": 250 / 3.6})
    assert env.observation_space.contains(obs)
    assert env.car.speed * 3.6 == pytest.approx(250)


def test_bundled_fly_is_measured_on_updated_shanghai_without_teacher(monkeypatch):
    from flydriver.cli import DEFAULT_POLICY_PATH
    from flydriver.graph import load_graph
    from flydriver.racing import RacingTeacher

    def forbidden(*args, **kwargs):
        raise AssertionError("Teacher accessed during learned evaluation")

    monkeypatch.setattr(TeacherDriver, "action", forbidden)
    monkeypatch.setattr(RacingTeacher, "action", forbidden)
    result = evaluate(load_graph(), DEFAULT_POLICY_PATH, runs=1, max_seconds=30)
    assert result["track_id"] == SHANGHAI_TRACK_ID
    assert result["driver"] == "learned_sensor_only"
    assert all(run["track_id"] == SHANGHAI_TRACK_ID for run in result["runs"])
    times = result["valid_lap_times_seconds"]
    assert result["best_valid_lap_time_seconds"] == (min(times) if times else None)
    assert result["runs"][0]["route_distance_reached_m"] > 0


@pytest.mark.parametrize("payload", [{"metadata": "null"}, {"observations": np.zeros((2, 20))}])
def test_malformed_demonstrations_have_actionable_errors(payload, small_graph, tmp_path):
    path = tmp_path / "bad.npz"
    np.savez(path, **payload)
    with pytest.raises(ValueError, match="Demonstration"):
        load_demonstrations(path, small_graph)


def test_fixed_evaluation_starts_and_perturbed_reset():
    assert full_lap_starts() == full_lap_starts()
    env = DrivingEnv()
    start = {"start_gate": 8, "lateral_offset": 2, "heading_offset": 0.05, "speed": 12}
    first, _ = env.reset(options=start)
    second, _ = env.reset(options=start)
    np.testing.assert_array_equal(first, second)
    assert env.tracker.next_gate == 8
    teacher = TeacherDriver(env.track)
    for _ in range(60):
        _, _, terminated, truncated, info = env.step(teacher.action(env.car))
        assert not terminated and not truncated, info
    assert info["lap_started"] and info["progress"] > 0
    assert info["next_checkpoint"] == 9


@pytest.mark.parametrize(
    "options",
    [
        {"start_gate": -1},
        {"start_gate": True},
        {"speed": 110},
        {"heading_offset": np.nan},
        {"lateral_offset": 20},
        {"unknown": 1},
    ],
)
def test_unsafe_starts_are_rejected(options):
    with pytest.raises(ValueError):
        DrivingEnv().reset(options=options)
