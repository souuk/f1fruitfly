import json

import pytest

from flydriver.cli import main


@pytest.fixture(autouse=True)
def isolated_training_artifacts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def test_graph_info_is_available_offline(capsys):
    assert main(["graph-info"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["neurons"] == 256


def test_missing_graph_has_actionable_error(tmp_path, capsys):
    assert main(["graph-info", "--graph", str(tmp_path / "absent.npz")]) == 1
    assert "flydriver:" in capsys.readouterr().err


@pytest.mark.parametrize(
    "command", ["play", "watch", "teacher", "fly", "evaluate", "collect-demos", "train"]
)
def test_retired_track_option_is_not_available(command, capsys):
    with pytest.raises(SystemExit) as error:
        main([command, "--legacy-track"])
    assert error.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def test_cross_track_training_option_is_not_available(capsys):
    with pytest.raises(SystemExit) as error:
        main(["train", "--transfer-track"])
    assert error.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def test_controller_checks_write_machine_readable_report(tmp_path, capsys):
    path = tmp_path / "acceptance.json"
    assert main(["check-controller", "--report", str(path)]) == 0
    assert json.loads(path.read_text())["passed"]
    assert json.loads(capsys.readouterr().out)["passed"]


def test_benchmark_rejects_invalid_arguments(capsys):
    assert main(["benchmark", "--iterations", "0"]) == 1
    assert "must be positive" in capsys.readouterr().err


def test_teacher_speed_cannot_override_learned_evaluation(capsys):
    assert main(["evaluate", "--target-speed-kmh", "250"]) == 1
    assert "cannot be applied to learned evaluation" in capsys.readouterr().err


@pytest.mark.parametrize(
    "args",
    [
        ["evaluate", "--target-speed-kmh", "216"],
        ["evaluate", "--teacher"],
        ["collect-demos"],
        ["collect-demos", "--target-speed-kmh", "216", "--teacher-plan", "racing.npz"],
    ],
)
def test_braking_target_cannot_change_neural_or_racing_teacher_driving(args, capsys):
    assert main([*args, "--braking-deceleration", "16"]) == 1
    assert "requires a centerline teacher" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_braking_target_rejects_invalid_values_before_writing_dataset(value, tmp_path, capsys):
    path = tmp_path / "invalid.npz"
    assert (
        main(
            [
                "collect-demos",
                "--target-speed-kmh",
                "216",
                "--braking-deceleration",
                value,
                "--output",
                str(path),
            ]
        )
        == 1
    )
    assert not path.exists()
    assert "finite and positive" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["collect-demos", "evaluate"])
def test_explicit_braking_target_is_offline_teacher_configuration(monkeypatch, command):
    from flydriver import learning

    calls = []
    target = "collect_demonstrations" if command == "collect-demos" else "evaluate"
    monkeypatch.setattr(learning, target, lambda *args, **kwargs: calls.append(kwargs) or {})
    args = [command, "--target-speed-kmh", "216", "--braking-deceleration", "16"]
    if command == "evaluate":
        args.append("--teacher")
    assert main(args) == 0
    assert calls[0]["teacher_plan"] is None
    assert calls[0]["teacher_config"].braking_deceleration == 16
    assert calls[0]["teacher_config"].max_speed == 60


def test_training_without_arguments_uses_frozen_curriculum_and_best_saved_weights(monkeypatch):
    from flydriver import cli, learning

    calls = []
    monkeypatch.setattr(
        learning, "train_imitation", lambda *args, **kwargs: calls.append((args, kwargs)) or {}
    )
    assert main(["train"]) == 0
    args, options = calls[0]
    assert args[0] == cli.DEFAULT_TRAINING_DATA
    assert options["initial_checkpoint"] == options["best_policy_store"].checkpoint
    bundled = json.loads(cli.DEFAULT_POLICY_PATH.with_name("best-fly.json").read_text())
    assert (
        options["best_policy_store"].state["selected_global_epoch"]
        == bundled["selected_global_epoch"]
    )
    assert options["driving_selection"]
    assert options["teacher_mix"] == 1


def test_gentle_teacher_mix_routes_to_training_without_changing_inference(monkeypatch):
    from flydriver import learning

    calls = []
    monkeypatch.setattr(learning, "train_imitation", lambda *a, **kw: calls.append(kw) or {})
    assert main(["train", "--teacher-mix", "0.2", "--learning-rate", "0.00001"]) == 0
    assert calls[0]["teacher_mix"] == 0.2
    assert calls[0]["learning_rate"] == 0.00001
    assert calls[0]["initial_checkpoint"] == calls[0]["best_policy_store"].checkpoint


def test_ppo_cli_routes_fresh_settings_and_restores_settings_on_resume(monkeypatch, tmp_path):
    from flydriver import reinforcement

    calls = []
    monkeypatch.setattr(reinforcement, "train_ppo", lambda **kw: calls.append(kw) or {})
    assert (
        main(
            [
                "train-ppo",
                "--timesteps",
                "4096",
                "--environments",
                "4",
                "--rollout-steps",
                "128",
                "--batch-size",
                "128",
                "--cpu-percent",
                "50",
                "--evaluation-workers",
                "2",
                "--initial-stage",
                "3",
            ]
        )
        == 0
    )
    assert calls[0]["timesteps"] == 4096 and calls[0]["cpu_percent"] == 50
    assert calls[0]["evaluation_workers"] == 2
    assert calls[0]["config"].environments == 4
    assert calls[0]["config"].rollout_steps == 128
    assert calls[0]["config"].batch_size == 128
    assert calls[0]["config"].curriculum == "sections"
    assert calls[0]["config"].initial_stage == 3
    pointer = tmp_path / "latest.json"
    assert main(["train-ppo", "--resume", str(pointer), "--timesteps", "8192"]) == 0
    assert calls[1]["config"] is None and calls[1]["resume"] == pointer
    assert calls[1]["timesteps"] == 8192
    assert calls[1]["evaluation_workers"] == 1


@pytest.mark.parametrize(
    "fresh_flag", ["--environments", "--rollout-steps", "--seed", "--initial-stage"]
)
def test_ppo_resume_cannot_silently_override_saved_training_settings(fresh_flag, capsys):
    assert main(["train-ppo", "--resume", "saved/latest.json", fresh_flag, "4"]) == 1
    assert "Resume restores PPO settings" in capsys.readouterr().err


@pytest.mark.parametrize(
    "args,threads", [([], 12), (["--cpu-percent", "50"], 8), (["--threads", "4"], 4)]
)
def test_training_routes_cpu_budget_to_the_actual_training_pool(monkeypatch, args, threads):
    from flydriver import learning, resources

    calls = []
    monkeypatch.setattr(resources, "available_cpu_count", lambda: 16)
    monkeypatch.setattr(learning, "train_imitation", lambda *a, **kw: calls.append(kw) or {})
    assert main(["train", *args]) == 0
    assert calls[0]["threads"] == threads


def test_cpu_budget_and_explicit_threads_are_mutually_exclusive():
    with pytest.raises(SystemExit):
        main(["train", "--cpu-percent", "75", "--threads", "12"])


def test_invalid_cpu_budget_fails_before_starting_training(capsys):
    assert main(["train", "--cpu-percent", "0"]) == 1
    assert "CPU percent" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["teacher", "fly"])
def test_explicit_driver_commands_reach_the_correct_runner(monkeypatch, command):
    from flydriver import cli, racing, viewer

    calls = []
    monkeypatch.setattr(viewer, "run_manual", lambda **kwargs: calls.append(kwargs))
    assert main([command, "--headless", "--frames", "3"]) == 0
    if command == "teacher":
        assert calls[0]["teacher_plan"] == racing.DEFAULT_RACING_PLAN
        assert "checkpoint" not in calls[0]
    else:
        assert calls[0]["checkpoint"] == cli.DEFAULT_POLICY_PATH
        assert "teacher_plan" not in calls[0]


def test_default_teacher_uses_bundled_racing_plan(monkeypatch):
    from flydriver import learning, racing

    calls = []
    monkeypatch.setattr(learning, "evaluate", lambda *args, **kwargs: calls.append(kwargs) or {})
    assert main(["evaluate", "--teacher", "--runs", "1"]) == 0
    assert calls[0]["teacher_plan"] == racing.DEFAULT_RACING_PLAN
    assert calls[0]["teacher_config"] is None
    assert main(["evaluate", "--teacher", "--target-speed-kmh", "250"]) == 0
    assert calls[1]["teacher_plan"] is None
    assert calls[1]["teacher_config"].max_speed == pytest.approx(250 / 3.6)


def test_zero_cruise_target_is_rejected(capsys):
    assert main(["collect-demos", "--target-speed-kmh", "0"]) == 1
    assert "positive" in capsys.readouterr().err


def test_watch_checkpoint_reaches_runner(monkeypatch, tmp_path):
    from flydriver import viewer

    calls = []
    monkeypatch.setattr(viewer, "run_manual", lambda **kwargs: calls.append(kwargs))
    path = tmp_path / "policy.pt"
    assert main(["watch", "--checkpoint", str(path), "--headless", "--frames", "3"]) == 0
    assert calls[0]["checkpoint"] == path


def test_watch_defaults_to_racing_teacher_and_can_select_fly(monkeypatch):
    from flydriver import cli, racing, viewer

    calls = []
    monkeypatch.setattr(viewer, "run_manual", lambda **kwargs: calls.append(kwargs))
    assert main(["watch"]) == 0
    assert calls[0]["teacher_plan"] == racing.DEFAULT_RACING_PLAN
    assert "checkpoint" not in calls[0]
    assert main(["watch", "--fly"]) == 0
    assert calls[1]["checkpoint"] == cli.DEFAULT_POLICY_PATH
    assert "teacher_plan" not in calls[1]


@pytest.mark.parametrize("command", [["fly"], ["watch", "--fly"], ["evaluate"]])
def test_automatic_neural_commands_resolve_the_current_best(monkeypatch, tmp_path, command):
    from flydriver import cli, learning, viewer

    winner = tmp_path / "new-best-at-871.pt"
    calls = []
    monkeypatch.setattr(cli, "best_checkpoint", lambda graph=None: winner)
    monkeypatch.setattr(viewer, "run_manual", lambda **kwargs: calls.append(kwargs["checkpoint"]))
    monkeypatch.setattr(
        learning, "evaluate", lambda graph, checkpoint, **kw: calls.append(checkpoint) or {}
    )
    assert main(command) == 0
    assert calls == [winner]


def test_watch_rejects_combining_fly_and_teacher_plan(tmp_path, capsys):
    assert main(["watch", "--fly", "--teacher-plan", str(tmp_path / "teacher.npz")]) == 1
    assert "cannot be combined" in capsys.readouterr().err


@pytest.mark.parametrize("raw,probe", [(False, False), (True, False), (False, True)])
def test_manual_input_mode_reaches_the_play_runner(monkeypatch, raw, probe):
    from flydriver import viewer

    calls = []
    monkeypatch.setattr(viewer, "run_manual", lambda **kwargs: calls.append(kwargs))
    args = ["play", "--headless", "--frames", "3"]
    if raw:
        args.append("--raw-inputs")
    if probe:
        args.append("--probe")
    assert main(args) == 0
    assert calls[0]["raw_inputs"] is raw
    assert calls[0]["probe"] is probe
