from dataclasses import dataclass

import numpy as np
import pytest
import torch

from flydriver.racing import RacingConfig
from scripts import collect_racing_state_practice as practice


@pytest.mark.parametrize("teacher_completes", [True, False])
def test_practice_labels_neural_actions_and_groups_related_teacher_prefixes(
    small_graph, tmp_path, monkeypatch, teacher_completes
):
    executed = []

    @dataclass
    class Tracker:
        high_water: float = 0.0

    class Environment:
        def __init__(self, track, **kwargs):
            self.track, self.car = track, None
            self.closed = False

        def reset(self, options=None):
            self.kind = "teacher" if options is not None else "neural"
            self.steps, self.done = 0, False
            self.ticks = 0
            self.tracker = Tracker()
            return np.zeros(20, dtype=np.float32), {}

        def step(self, action):
            executed.append((self.kind, action.copy()))
            self.steps += 1
            self.tracker.high_water += 0.02
            self.done = self.steps == 2
            return (
                np.zeros(20, dtype=np.float32),
                0,
                self.done,
                False,
                {
                    "lap_complete": self.done and teacher_completes,
                    "lap_valid": teacher_completes,
                    "termination_reason": "lap_complete" if self.done else "",
                },
            )

        def close(self):
            self.closed = True

    class Teacher:
        config = RacingConfig()

        def action(self, car):
            return np.array([0.1, 0.5], dtype=np.float32)

    monkeypatch.setattr(practice, "DrivingEnv", Environment)
    monkeypatch.setattr(practice, "load_graph", lambda: small_graph)
    monkeypatch.setattr(practice.RacingTeacher, "load", lambda *args: Teacher())
    monkeypatch.setattr(
        practice, "load_driving_controller", lambda *args: lambda obs: torch.zeros(2)
    )
    monkeypatch.setattr(
        practice,
        "capture_driving_state",
        lambda env: {
            "tracker": {"high_water": env.tracker.high_water},
        },
    )

    def restore(env, state, **kwargs):
        env.tracker.high_water = state["tracker"]["high_water"]
        return np.zeros(20, dtype=np.float32)

    monkeypatch.setattr(practice, "restore_driving_state", restore)
    source, plan = tmp_path / "source.pt", tmp_path / "teacher.npz"
    source.write_bytes(b"checkpoint")
    plan.write_bytes(b"plan")
    output = tmp_path / "practice.npz"
    if not teacher_completes:
        with pytest.raises(ValueError, match="Teacher source lap"):
            practice.collect_practice(source, plan, output)
        assert not output.exists()
        assert all(kind == "teacher" for kind, _ in executed)
        return
    metadata = practice.collect_practice(source, plan, output)
    with np.load(output, allow_pickle=False) as data:
        assert set(data["episodes"].tolist()) == {0, 1}
        np.testing.assert_allclose(data["actions"], np.tile([0.1, 0.5], (len(data["actions"]), 1)))
    assert all(np.array_equal(action, np.zeros(2)) for kind, action in executed if kind == "neural")
    assert all(row["teacher_prefix"] for row in metadata["continuations"])
    assert metadata["laps"] == 0
    assert "completion_rate" not in metadata
    assert len(metadata["source_groups"]) == 2
