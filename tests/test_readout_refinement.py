import pytest
import torch

from flydriver.controller import FlyController
from flydriver.readout_refinement import (
    corrected_actor,
    mixed_logit_delta,
    readout_features,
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
