import hashlib
import json

import numpy as np
import pytest

from flydriver.learning import DATA_VERSION, load_demonstrations
from flydriver.sensing import OBSERVATION_SCHEMA
from flydriver.track import SHANGHAI_TRACK_ID
from scripts.filter_teacher_demonstrations import filter_teacher


def teacher_data(path, graph, **changes):
    metadata = {
        "data_version": DATA_VERSION,
        "graph_id": graph.graph_id,
        "track_id": SHANGHAI_TRACK_ID,
        "observation_schema": OBSERVATION_SCHEMA,
        "rollout_checkpoint_sha256": None,
        "policy_laps": 0,
        "policy_probability_on_sections": 0,
        "laps": 1,
        "sections": 2,
        "teacher_plan_sha256": "a" * 64,
        "episodes": [{"valid": True}, {"valid": False}, {"valid": True}],
        **changes,
    }
    np.savez(
        path,
        observations=np.arange(120, dtype=np.float32).reshape(6, 20) / 120,
        actions=np.arange(12, dtype=np.float32).reshape(6, 2) / 12,
        episodes=np.repeat(np.arange(3), 2),
        metadata=json.dumps(metadata),
    )


def test_teacher_filter_preserves_exact_successful_samples_and_source(tmp_path, small_graph):
    source, output = tmp_path / "source.npz", tmp_path / "filtered.npz"
    teacher_data(source, small_graph)
    raw = source.read_bytes()
    original = load_demonstrations(source, small_graph)
    result = filter_teacher(source, output, small_graph)
    observations, actions, episodes, metadata = load_demonstrations(output, small_graph)
    np.testing.assert_array_equal(observations, original[0][[0, 1, 4, 5]])
    np.testing.assert_array_equal(actions, original[1][[0, 1, 4, 5]])
    np.testing.assert_array_equal(episodes, [0, 0, 1, 1])
    assert metadata["teacher_plan_sha256"] == "a" * 64
    assert metadata["retained_source_episode_ids"] == [0, 2]
    assert metadata["source_dataset"]["sha256"] == hashlib.sha256(raw).hexdigest()
    assert metadata["rejected_teacher_episodes"] == [{"source_episode_id": 1, "valid": False}]
    assert result["laps"] == result["sections"] == 1
    assert result["source_samples"] == 6 and result["samples"] == 4
    assert source.read_bytes() == raw
    before = output.read_bytes()
    with pytest.raises(ValueError, match="preserved"):
        filter_teacher(source, output, small_graph)
    assert output.read_bytes() == before


@pytest.mark.parametrize(
    "changes",
    [
        {"rollout_checkpoint_sha256": "b" * 64},
        {"policy_laps": 1},
        {"policy_probability_on_sections": 0.5},
        {"correction_collection": {"rollout_checkpoint_sha256": "b" * 64}},
        {"episodes": [{"valid": True}, {"valid": False}, {"valid": False}]},
        {"episodes": [{"valid": True}]},
    ],
)
def test_teacher_filter_rejects_neural_rollouts_or_invalid_episode_selection(
    tmp_path, small_graph, changes
):
    source, output = tmp_path / "source.npz", tmp_path / "filtered.npz"
    teacher_data(source, small_graph, **changes)
    with pytest.raises(ValueError, match="teacher|Teacher"):
        filter_teacher(source, output, small_graph)
    assert not output.exists()
