import json
import runpy
from pathlib import Path
from types import SimpleNamespace

from flydriver.track import SHANGHAI_TRACK_ID
from scripts.collect_failure_recoveries import select_handoffs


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
