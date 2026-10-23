import pytest
import torch

from flydriver.controller import FlyController
from flydriver.readout_refinement import (
    blend_readout,
    corrected_actor,
    mixed_logit_delta,
    readout_features,
    refine_hidden_readout,
    solve_readout_delta,
)


def test_ridge_recovers_a_known_linear_correction_and_anchoring_limits_drift():
    torch.manual_seed(9)
    x = torch.randn(60, 5, dtype=torch.float64)
    true = torch.randn(2, 5, dtype=torch.float64) * 0.1
    y = x @ true.T
    fitted = solve_readout_delta(x, y, x, anchor_weight=0, ridge=1e-9)
    torch.testing.assert_close(fitted, true, rtol=1e-6, atol=1e-8)
    anchored = solve_readout_delta(x, y, x, anchor_weight=100, ridge=1e-9)
    assert (x @ anchored.T).square().mean() < (x @ fitted.T).square().mean() / 100


@pytest.mark.parametrize("hidden", [0, 8])
def test_frozen_features_reconstruct_logits_and_only_the_final_layer_changes(small_graph, hidden):
    actor = FlyController(small_graph, readout_hidden=hidden, learn_edge_gains=True)
    observations = torch.rand(30, 20)
    features = readout_features(actor, observations)
    head = actor.readout[-1] if hidden else actor.readout
    weights = torch.cat((head.weight.double(), head.bias.double()[:, None]), dim=1)
    with torch.inference_mode():
        torch.testing.assert_close((features @ weights.T).tanh().float(), actor(observations))
    delta = torch.randn_like(weights) * 0.001
    child = corrected_actor(actor, delta, {"selected_global_epoch": 6000})
    for key, value in actor.state_dict().items():
        final_keys = (
            {"readout.2.weight", "readout.2.bias"} if hidden else {"readout.weight", "readout.bias"}
        )
        if key not in final_keys:
            torch.testing.assert_close(child.state_dict()[key], value, rtol=0, atol=0)
    assert child.training_metadata["method"] == "anchored_teacher_readout_ridge"


def test_zero_mix_and_matching_saturated_targets_do_not_desaturate_parent():
    logits = torch.tensor([[20.0, -20.0], [0.3, -0.6]])
    assert not mixed_logit_delta(logits, [[-1, 1], [0, 0]], 0).any()
    assert not mixed_logit_delta(logits, logits.double().tanh(), 1).any()
    delta = mixed_logit_delta(logits, [[-1, 1], [0, 0]], 0.2)
    assert delta[0, 0] < 0 and delta[0, 1] > 0 and torch.isfinite(delta).all()


@pytest.mark.parametrize("anchor,ridge", [(-1, 1), (1, 0), (1, float("nan"))])
def test_invalid_regularizers_are_rejected(anchor, ridge):
    with pytest.raises(ValueError):
        solve_readout_delta(
            torch.ones(2, 3), torch.ones(2, 2), torch.ones(2, 3), anchor_weight=anchor, ridge=ridge
        )


def test_hidden_refinement_learns_without_changing_core_or_parent(small_graph, tmp_path):
    torch.manual_seed(73)
    parent = FlyController(small_graph, readout_hidden=8, learn_edge_gains=True)
    initial = {key: value.clone() for key, value in parent.state_dict().items()}
    activity = torch.rand(128, 4) * 0.1
    activity[:, 0] += 1
    anchors = -activity
    delta = torch.full((128, 2), 0.04)
    fitted = refine_hidden_readout(
        parent,
        activity,
        delta,
        anchors,
        learning_rate=0.003,
        anchor_weight=10,
        snapshots=(150,),
    )
    child, metrics = fitted[0]
    assert metrics["correction_logit_mse"] < metrics["initial_correction_logit_mse"] / 10
    assert metrics["anchor_action_max"] < 0.01
    for key, value in initial.items():
        torch.testing.assert_close(parent.state_dict()[key], value, rtol=0, atol=0)
        if not key.startswith("readout."):
            torch.testing.assert_close(child.state_dict()[key], value, rtol=0, atol=0)
    path = tmp_path / "refined.pt"
    child.save(path)
    restored = FlyController.load(path, small_graph)
    observation = torch.rand(8, 20)
    torch.testing.assert_close(child(observation), restored(observation), rtol=0, atol=0)


def test_zero_correction_preserves_hidden_readout_exactly(small_graph):
    parent = FlyController(small_graph, readout_hidden=8)
    activity = torch.rand(4, 4)
    fitted = refine_hidden_readout(parent, activity, torch.zeros(4, 2), activity, snapshots=(2,))
    for key, value in parent.state_dict().items():
        torch.testing.assert_close(fitted[0][0].state_dict()[key], value, rtol=0, atol=0)


@pytest.mark.parametrize(
    "options", [{"snapshots": (2, 1)}, {"anchor_weight": -1}, {"batch_size": 0}]
)
def test_hidden_refinement_rejects_invalid_config(small_graph, options):
    parent = FlyController(small_graph, readout_hidden=8)
    with pytest.raises(ValueError, match="schedule"):
        refine_hidden_readout(
            parent, torch.ones(2, 4), torch.zeros(2, 2), torch.ones(2, 4), **options
        )


def test_hidden_refinement_rejects_invalid_activity_and_missing_hidden(small_graph):
    parent = FlyController(small_graph)
    with pytest.raises(ValueError, match="existing hidden"):
        refine_hidden_readout(parent, torch.ones(2, 4), torch.zeros(2, 2), torch.ones(2, 4))
    parent = FlyController(small_graph, readout_hidden=8)
    with pytest.raises(ValueError, match="finite neural"):
        refine_hidden_readout(parent, torch.ones(2, 3), torch.zeros(2, 2), torch.ones(2, 4))


def test_readout_blend_endpoints_and_core_are_exact(small_graph):
    parent = FlyController(small_graph, readout_hidden=8)
    fitted = corrected_actor(parent, torch.full((2, 9), 0.01), {})
    for fraction, expected in ((0.0, parent), (1.0, fitted)):
        blended = blend_readout(parent, fitted, fraction)
        for key, value in expected.state_dict().items():
            torch.testing.assert_close(blended.state_dict()[key], value, rtol=0, atol=0)
    shrunk = blend_readout(parent, fitted, 0.01)
    torch.testing.assert_close(
        shrunk.readout[-1].bias - parent.readout[-1].bias, torch.full((2,), 1e-4)
    )
    with torch.no_grad():
        fitted.encoder.bias.add_(0.001)
    with pytest.raises(ValueError, match="unchanged neural core"):
        blend_readout(parent, fitted, 0.01)


@pytest.mark.parametrize("fraction", [-0.001, 1.001, float("nan")])
def test_readout_blend_rejects_invalid_fraction(small_graph, fraction):
    parent = FlyController(small_graph, readout_hidden=8)
    with pytest.raises(ValueError, match="blend fraction"):
        blend_readout(parent, parent, fraction)
