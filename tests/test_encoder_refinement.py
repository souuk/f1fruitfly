import json

import numpy as np
import pytest
import torch

from flydriver.controller import FlyController
from flydriver.encoder_refinement import load_corrections, refine_encoder
from flydriver.track import SHANGHAI_TRACK_ID
from scripts.diagnose_sensor_encoding import sensor_jacobians


def test_encoder_can_learn_without_changing_graph_readout_or_parent(small_graph, tmp_path):
    torch.manual_seed(74)
    parent = FlyController(small_graph, readout_hidden=8, learn_edge_gains=True)
    original = {k: v.clone() for k, v in parent.state_dict().items()}
    observations = torch.rand(80, 20)
    anchors = -observations
    with torch.no_grad():
        target = (parent(observations) + 0.02).clamp(-1, 1)
    candidate, metrics = refine_encoder(
        parent,
        observations,
        target,
        anchors,
        mix=1,
        anchor_weight=0,
        learning_rate=0.003,
        snapshots=(150,),
    )[0]
    assert metrics["correction_logit_mse"] < metrics["initial_correction_logit_mse"] / 4
    assert metrics["folded_vs_training_action_max"] < 1e-5
    for key, value in original.items():
        assert torch.equal(value, parent.state_dict()[key])
        if not key.startswith("encoder."):
            assert torch.equal(value, candidate.state_dict()[key])
    path = tmp_path / "encoder.pt"
    candidate.save(path)
    restored = FlyController.load(path, small_graph)
    torch.testing.assert_close(restored(observations), candidate(observations), rtol=0, atol=0)


def test_zero_encoder_correction_preserves_parent_exactly(small_graph):
    parent = FlyController(small_graph)
    observations = torch.rand(20, 20)
    candidate, _ = refine_encoder(
        parent, observations, torch.zeros(20, 2), observations, mix=0, snapshots=(2,)
    )[0]
    for key, value in parent.state_dict().items():
        assert torch.equal(value, candidate.state_dict()[key])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mix": -1},
        {"anchor_weight": -1},
        {"learning_rate": float("nan")},
        {"snapshots": (2, 1)},
        {"batch_size": 0},
    ],
)
def test_invalid_encoder_refinement_rejected(small_graph, kwargs):
    with pytest.raises(ValueError):
        refine_encoder(
            FlyController(small_graph),
            torch.rand(5, 20),
            torch.zeros(5, 2),
            torch.rand(3, 20),
            **kwargs,
        )


def test_analytic_sensor_jacobian_matches_autograd_through_graph(small_graph):
    torch.manual_seed(102)
    actor = FlyController(small_graph, learn_edge_gains=True)
    observations = torch.rand(3, 20)
    activity, actual = sensor_jacobians(actor, observations)[-1]
    for index, observation in enumerate(observations):
        expected = torch.autograd.functional.jacobian(lambda x: actor._propagate(x)[0], observation)
        torch.testing.assert_close(actual[index], expected)
    torch.testing.assert_close(activity, actor._propagate(observations)[0])


@pytest.mark.parametrize("invalid", [None, "track", "parent", "sensors", "targets", "anchors"])
def test_correction_archive_schema_checks_identity_and_values(small_graph, tmp_path, invalid):
    metadata = {
        "track_id": SHANGHAI_TRACK_ID,
        "graph_id": small_graph.graph_id,
        "parent_sha256": "a" * 64,
    }
    arrays = {
        "observations": np.ones((4, 20), dtype=np.float32) * 0.1,
        "targets": np.zeros((4, 2), dtype=np.float32),
        "anchors": np.zeros((3, 20), dtype=np.float32),
    }
    if invalid in ("track", "parent"):
        metadata["track_id" if invalid == "track" else "parent_sha256"] = "wrong"
    elif invalid == "sensors":
        arrays["observations"][0, 0] = -0.1
    elif invalid == "targets":
        arrays["targets"][0, 0] = np.nan
    elif invalid == "anchors":
        arrays["anchors"] = np.zeros((3, 19), dtype=np.float32)
    path = tmp_path / "corrections.npz"
    np.savez_compressed(path, **arrays, metadata=json.dumps(metadata))
    if invalid:
        with pytest.raises(ValueError):
            load_corrections(path, small_graph, parent_sha256="a" * 64)
    else:
        assert load_corrections(path, small_graph, parent_sha256="a" * 64)[3] == metadata
