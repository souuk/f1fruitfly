import hashlib
import json
import runpy
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from flydriver.graph import load_graph
from flydriver.teacher import TeacherConfig
from flydriver.track import SHANGHAI_TRACK_ID
from scripts.collect_failure_recoveries import collect, select_handoffs
from scripts.recover_curriculum_trial import recovery_actor


def rejected_trial(tmp_path):
    rows = []
    for name, distance in (("early", 1000), ("late", 4000)):
        path = tmp_path / f"{name}.pt"
        path.write_bytes(name.encode())
        rows.append(
            {
                "checkpoint_path": str(path),
                "evaluation": {
                    "track_id": SHANGHAI_TRACK_ID,
                    "graph_id": load_graph().graph_id,
                    "driver": "learned_sensor_only",
                    "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "completion_rate": 0,
                    "median_valid_lap_time_seconds": None,
                    "mean_route_distance_reached_m": distance,
                },
            }
        )
    return {
        "track_id": SHANGHAI_TRACK_ID,
        "promoted": False,
        "training": {
            "data_sha256": hashlib.sha256(b"base fixture").hexdigest(),
            "driving_selection_history": rows,
        },
    }


@pytest.mark.parametrize("corruption", ["hash", "track", "promoted"])
def test_recovery_actor_rejects_unmatched_identity_or_already_promoted_trial(tmp_path, corruption):
    report = rejected_trial(tmp_path)
    assert recovery_actor(report).name == "late.pt"
    if corruption == "hash":
        (tmp_path / "late.pt").write_bytes(b"replaced after evaluation")
    elif corruption == "track":
        report["training"]["driving_selection_history"][-1]["evaluation"]["track_id"] = "wrong"
    else:
        report["promoted"] = True
    with pytest.raises(ValueError, match="identity|rejected"):
        recovery_actor(report)


@pytest.mark.parametrize(
    "outcome",
    [
        "accept",
        "reject",
        "collection_failure",
        "wrong_base",
        "racing",
        "wrong_plan",
        "missing_plan",
        "cruise_plan",
    ],
)
def test_bounded_recovery_uses_measured_failed_actor_and_stops_on_errors(
    tmp_path, monkeypatch, outcome
):
    main = runpy.run_path("scripts/recover_curriculum_trial.py")["main"]
    namespace = main.__globals__
    trial = tmp_path / "trial.json"
    trial.write_text(json.dumps(rejected_trial(tmp_path)))
    original = trial.read_bytes()
    base = tmp_path / "base.npz"
    base.write_bytes(b"base fixture")
    if outcome == "wrong_base":
        base.write_bytes(b"another curriculum")
    output = tmp_path / "recovery"
    arguments = ["recover", "--trial", str(trial), "--base", str(base), "--output", str(output)]
    plan = tmp_path / "teacher.npz"
    plan.write_bytes(b"fixture racing plan")
    metadata = {
        "teacher_config": {"max_speed": 36, "braking_deceleration": 12, "lookahead_seconds": 0.7}
    }
    if outcome in ("racing", "wrong_plan", "missing_plan"):
        metadata = {
            "teacher_config": {"speed_cap_mps": 48},
            "teacher_plan_sha256": hashlib.sha256(plan.read_bytes()).hexdigest(),
        }
    if outcome == "wrong_plan":
        plan.write_bytes(b"different racing plan")
    if outcome in ("racing", "wrong_plan", "cruise_plan"):
        arguments.extend(["--teacher-plan", str(plan)])
    monkeypatch.setattr("sys.argv", arguments)
    monkeypatch.setitem(
        namespace,
        "load_demonstrations",
        lambda *a: (None, None, None, metadata),
    )
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        if len(commands) == 1:
            assert command[command.index("--checkpoint") + 1] == str(tmp_path / "late.pt")
            if outcome == "racing":
                assert command[command.index("--teacher-plan") + 1] == str(plan)
                assert "--max-speed" not in command
            else:
                config = json.loads(
                    Path(command[command.index("--teacher-config") + 1]).read_text()
                )
                assert config["max_speed"] == 36
                assert config["braking_deceleration"] == 12
                assert config["lookahead_seconds"] == 0.7
            if outcome == "collection_failure":
                raise subprocess.CalledProcessError(1, command)
        if len(commands) == 3:
            assert command[command.index("--initialize-from") + 1] == str(tmp_path / "late.pt")
            training = Path(command[command.index("--output") + 1])
            training.mkdir()
            (training / "report.json").write_text(
                json.dumps({"promoted": outcome == "accept", "global_best": {"saved": True}})
            )

    monkeypatch.setattr(namespace["subprocess"], "run", run)
    if outcome in ("wrong_base", "wrong_plan", "missing_plan", "cruise_plan"):
        with pytest.raises(ValueError, match="base dataset|teacher plan"):
            main()
        assert not commands
        assert not output.exists()
    elif outcome == "collection_failure":
        with pytest.raises(subprocess.CalledProcessError):
            main()
        assert len(commands) == 1
        assert not (output / "report.json").exists()
        assert (output / "source.json").exists()
    else:
        main()
        result = json.loads((output / "report.json").read_text())
        assert result["promoted"] == (outcome == "accept")
        assert len(commands) == 3
    assert trial.read_bytes() == original
    assert base.read_bytes() == (
        b"another curriculum" if outcome == "wrong_base" else b"base fixture"
    )


def test_racing_recovery_cannot_also_override_cruise_speed(tmp_path):
    output = tmp_path / "corrections.npz"
    with pytest.raises(ValueError, match="Choose one teacher"):
        collect(tmp_path / "absent.pt", output, max_speed=36, teacher_plan=tmp_path / "absent.npz")
    assert not output.exists()


@pytest.mark.parametrize("other", [{"max_speed": 36}, {"teacher_plan": Path("absent.npz")}])
def test_full_recovery_configuration_cannot_be_mixed_with_another_teacher(tmp_path, other):
    output = tmp_path / "corrections.npz"
    with pytest.raises(ValueError, match="Choose one teacher"):
        collect(
            tmp_path / "absent.pt",
            output,
            teacher_config=TeacherConfig(max_speed=36, braking_deceleration=16),
            **other,
        )
    assert not output.exists()


def test_recovery_api_requires_a_validated_teacher_configuration(tmp_path):
    output = tmp_path / "corrections.npz"
    with pytest.raises(ValueError, match="validated TeacherConfig"):
        collect(tmp_path / "absent.pt", output, teacher_config={"max_speed": -1})
    assert not output.exists()


def test_failure_handoffs_precede_requested_lag_and_do_not_duplicate_states():
    states = [{"ticks": tick} for tick in (1200, 1380, 1680, 2040, 2280)]
    selected = select_handoffs(states, failure_time=20)
    assert [state["ticks"] for state in selected] == [2040, 1680, 1200]
    assert select_handoffs([{"ticks": 30}], failure_time=3.5, seconds=(3, 3.1, 3.2)) == [
        {"ticks": 30}
    ]
    assert select_handoffs(states, failure_time=1) == []


def test_speed_curriculum_stops_after_a_rejected_stage(tmp_path, monkeypatch):
    main = runpy.run_path("scripts/advance_cruise_curriculum.py")["main"]
    namespace = main.__globals__
    initial = tmp_path / "initial.pt"
    initial.write_bytes(b"immutable fixture")
    state = {"track_id": SHANGHAI_TRACK_ID, "evaluation": {"completion_rate": 1.0}}
    monkeypatch.setitem(
        namespace, "BestPolicyStore", lambda *args: SimpleNamespace(checkpoint=initial, state=state)
    )
    monkeypatch.setitem(namespace, "load_graph", lambda: None)
    speeds = []

    def collection(path, graph, **kwargs):
        speeds.append(kwargs["teacher_config"].max_speed)
        return {"track_id": SHANGHAI_TRACK_ID}

    def training(command, **kwargs):
        trial = Path(command[command.index("--output") + 1])
        trial.mkdir()
        (trial / "report.json").write_text(
            json.dumps({"promoted": False, "global_best": state}), encoding="utf-8"
        )

    monkeypatch.setitem(namespace, "collect_demonstrations", collection)
    monkeypatch.setattr(namespace["subprocess"], "run", training)
    output = tmp_path / "curriculum"
    monkeypatch.setattr("sys.argv", ["curriculum", "--output", str(output), "--speeds", "24", "36"])
    main()
    report = json.loads((output / "report.json").read_text())
    assert speeds == [24]
    assert len(report["stages"]) == 1
    assert "did not improve" in report["stop_reason"]
    assert initial.read_bytes() == b"immutable fixture"
