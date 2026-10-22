import json

import pytest

from flydriver.cli import main


def test_graph_info_is_available_offline(capsys):
    assert main(["graph-info"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["neurons"] == 256


def test_missing_graph_has_actionable_error(tmp_path, capsys):
    assert main(["graph-info", "--graph", str(tmp_path / "absent.npz")]) == 1
    assert "flydriver:" in capsys.readouterr().err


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


def test_training_requires_demonstrations():
    with pytest.raises(SystemExit) as exit_info:
        main(["train"])
    assert exit_info.value.code == 2


def test_watch_checkpoint_reaches_runner(monkeypatch, tmp_path):
    from flydriver import viewer

    calls = []
    monkeypatch.setattr(viewer, "run_manual", lambda **kwargs: calls.append(kwargs))
    path = tmp_path / "policy.pt"
    assert main(["watch", "--checkpoint", str(path), "--headless", "--frames", "3"]) == 0
    assert calls[0]["checkpoint"] == path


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
