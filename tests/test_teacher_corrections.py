import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from flydriver.learning import DATA_VERSION, load_demonstrations
from flydriver.sensing import OBSERVATION_SCHEMA
from flydriver.track import SHANGHAI_TRACK_ID


def test_reusing_corrections_preserves_labels_and_separates_episode_ids(
    tmp_path, small_graph, monkeypatch
):
    collect = runpy.run_path(str(Path("scripts/collect_teacher_corrections.py")))["collect"]
    monkeypatch.setitem(collect.__globals__, "load_graph", lambda: small_graph)

    def forbidden(*args, **kwargs):
        raise AssertionError("Reusing corrections must not run a teacher or drive")

    monkeypatch.setitem(collect.__globals__, "collect_demonstrations", forbidden)
    paths = [tmp_path / "base.npz", tmp_path / "corrections.npz"]
    for index, path in enumerate(paths):
        metadata = {
            "data_version": DATA_VERSION,
            "graph_id": small_graph.graph_id,
            "track_id": SHANGHAI_TRACK_ID,
            "observation_schema": OBSERVATION_SCHEMA,
            "episodes": [{"source": index}, {"source": index}],
        }
        np.savez(
            path,
            observations=np.full((4, 20), index / 2, dtype=np.float32),
            actions=np.full((4, 2), index / 4, dtype=np.float32),
            episodes=np.array([7, 7, 12, 12]),
            metadata=json.dumps(metadata),
        )
    before = [path.read_bytes() for path in paths]
    args = SimpleNamespace(base=paths[0], corrections=paths[1], output=tmp_path / "combined.npz")
    collect(args)
    observations, actions, episodes, metadata = load_demonstrations(args.output, small_graph)
    np.testing.assert_array_equal(episodes, [0, 0, 1, 1, 2, 2, 3, 3])
    assert np.all(observations[:4] == 0) and np.all(observations[4:] == 0.5)
    assert np.all(actions[:4] == 0) and np.all(actions[4:] == 0.25)
    assert metadata["samples"] == 8
    assert len(metadata["source_datasets"]) == 2
    assert [path.read_bytes() for path in paths] == before
    with pytest.raises(ValueError, match="preserved"):
        collect(args)
    np.testing.assert_array_equal(load_demonstrations(args.output, small_graph)[2], episodes)


@pytest.mark.parametrize("changed", ["braking", "speed", "plan"])
def test_mismatched_teacher_labels_are_rejected_without_mutating_sources(
    tmp_path, small_graph, monkeypatch, changed
):
    collect = runpy.run_path("scripts/collect_teacher_corrections.py")["collect"]
    monkeypatch.setitem(collect.__globals__, "load_graph", lambda: small_graph)
    paths = [tmp_path / "base.npz", tmp_path / "corrections.npz"]
    for index, path in enumerate(paths):
        metadata = {
            "data_version": DATA_VERSION,
            "graph_id": small_graph.graph_id,
            "track_id": SHANGHAI_TRACK_ID,
            "observation_schema": OBSERVATION_SCHEMA,
            "teacher_config": {"max_speed": 60, "braking_deceleration": 8},
            "teacher_plan_sha256": None,
            "episodes": [{}, {}],
        }
        if index:
            if changed == "braking":
                metadata["teacher_config"]["braking_deceleration"] = 16
            elif changed == "speed":
                metadata["teacher_config"]["max_speed"] = 48
            else:
                metadata["teacher_plan_sha256"] = "different-plan"
        np.savez(
            path,
            observations=np.zeros((4, 20), dtype=np.float32),
            actions=np.zeros((4, 2), dtype=np.float32),
            episodes=np.array([0, 0, 1, 1]),
            metadata=json.dumps(metadata),
        )
    original = [path.read_bytes() for path in paths]
    output = tmp_path / "combined.npz"
    with pytest.raises(ValueError, match="matching teacher"):
        collect(SimpleNamespace(base=paths[0], corrections=paths[1], output=output))
    assert not output.exists()
    assert original == [path.read_bytes() for path in paths]
