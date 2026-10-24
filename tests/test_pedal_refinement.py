from copy import deepcopy

import pytest
import torch

from flydriver.controller import FlyController
from flydriver.readout_refinement import refine_pedal_readout


@pytest.mark.parametrize("hidden", [0, 8])
@pytest.mark.parametrize("objective", ["logits", "actions"])
def test_pedal_fit_preserves_parent_and_steering_while_learning_a_pedal_change(
    small_graph, hidden, objective, tmp_path
):
    torch.manual_seed(12)
    parent = FlyController(small_graph, learn_edge_gains=True, readout_hidden=hidden).eval()
    original = deepcopy(parent.state_dict())
    teacher = deepcopy(parent)
    head = teacher.readout[-1] if hidden else teacher.readout
    with torch.no_grad():
        head.bias[1] += 0.15
    observations = torch.randn(256, 20) * 0.2
    held_out = torch.randn(64, 20) * 0.2
    with torch.inference_mode():
        targets = teacher(observations)
    fitted, metrics = refine_pedal_readout(
        parent, observations, targets, mix=1, ridge=1e-5, objective=objective
    )
    key = "readout.2" if hidden else "readout"
    for name, value in original.items():
        assert torch.equal(parent.state_dict()[name], value)
        if name in (f"{key}.weight", f"{key}.bias"):
            assert torch.equal(fitted.state_dict()[name][0], value[0])
        else:
            assert torch.equal(fitted.state_dict()[name], value)
    with torch.inference_mode():
        before, after, desired = parent(held_out), fitted(held_out), teacher(held_out)
    assert torch.equal(before[:, 0], after[:, 0])
    assert ((after[:, 1] - desired[:, 1]) ** 2).mean() < (
        (before[:, 1] - desired[:, 1]) ** 2
    ).mean() / 10
    assert metrics["linearized_target_mse"] < metrics["initial_target_mse"]
    path = tmp_path / "pedal.pt"
    fitted.save(path)
    loaded = FlyController.load(path, small_graph).eval()
    with torch.inference_mode():
        assert torch.equal(loaded(held_out), after)


def test_action_fit_does_not_chase_an_already_saturated_matching_command(small_graph):
    parent = FlyController(small_graph).eval()
    with torch.no_grad():
        parent.readout.weight[1].zero_()
        parent.readout.bias[1] = 30
    observations = torch.randn(32, 20)
    with torch.inference_mode():
        targets = parent(observations)
    fitted, metrics = refine_pedal_readout(
        parent, observations, targets, mix=1, ridge=1e-5, objective="actions"
    )
    assert metrics["pedal_parameter_delta_norm"] == 0
    assert all(
        torch.equal(value, fitted.state_dict()[key]) for key, value in parent.state_dict().items()
    )
