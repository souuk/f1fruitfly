from dataclasses import replace

import pytest
import torch

from flydriver.controller import FlyController
from flydriver.diagnostics import check_controller
from flydriver.graph import load_graph


@pytest.fixture(autouse=True)
def single_thread_cpu():
    torch.set_num_threads(1)
    torch.manual_seed(7)


@pytest.mark.parametrize("shape", [(20,), (5, 20), (2, 5, 20)])
def test_actions_have_expected_shape_and_bounds(small_graph, shape):
    model = FlyController(small_graph)
    actions = model(torch.randn(shape))
    assert actions.shape == (*shape[:-1], 2)
    assert torch.isfinite(actions).all()
    assert (actions.abs() <= 1).all()


@pytest.mark.parametrize(
    "inputs",
    [
        torch.zeros(19),
        torch.full((20,), float("nan")),
        torch.full((20,), float("inf")),
        torch.ones(20, dtype=torch.int64),
    ],
)
def test_invalid_sensor_inputs_are_rejected(small_graph, inputs):
    with pytest.raises(ValueError, match="observations|Observations"):
        FlyController(small_graph)(inputs)


def test_activity_is_real_and_controller_has_no_cross_step_state(small_graph):
    model = FlyController(small_graph)
    inputs = torch.randn(4, 20)
    expected = model(inputs)
    actions, history = model.forward_with_activity(inputs)
    torch.testing.assert_close(actions, expected, rtol=0, atol=0)
    assert history.shape == (4, 3, small_graph.node_count)
    model(torch.randn(8, 20))
    torch.testing.assert_close(model(inputs), expected, rtol=0, atol=0)
    assert "adjacency" not in dict(model.named_parameters())


def test_gradients_cross_graph_but_do_not_train_wiring(small_graph):
    model = FlyController(small_graph)
    matrix = model.adjacency.clone()
    loss = model(torch.randn(8, 20)).square().mean()
    loss.backward()
    for parameter in (model.encoder.weight, model.readout.weight):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.norm() > 0
    assert model.adjacency.grad is None
    torch.testing.assert_close(matrix, model.adjacency, rtol=0, atol=0)


def test_positive_edge_gains_preserve_pattern_sign_and_normalization(small_graph, tmp_path):
    model = FlyController(small_graph, learn_edge_gains=True)
    original = model.adjacency.clone()
    with torch.no_grad():
        model.edge_log_gain.copy_(torch.linspace(-2, 2, len(model.edge_log_gain)))
    effective = model.effective_adjacency()
    assert torch.equal(effective != 0, original != 0)
    assert torch.equal(effective.sign(), original.sign())
    totals = effective.abs().sum(dim=1)
    torch.testing.assert_close(totals[totals > 0], torch.ones_like(totals[totals > 0]))
    inputs = torch.randn(8, 20)
    actions = model(inputs)
    actions.square().mean().backward()
    assert model.edge_log_gain.grad is not None
    assert torch.isfinite(model.edge_log_gain.grad).all()
    assert model.edge_log_gain.grad.norm() > 0
    torch.testing.assert_close(model.adjacency, original, rtol=0, atol=0)
    path = tmp_path / "gains.pt"
    model.save(path)
    restored = FlyController.load(path, small_graph)
    assert restored.connectivity_mode == "positive_edge_gains"
    assert restored.graph_id == model.graph_id
    torch.testing.assert_close(restored(inputs), actions, rtol=0, atol=0)


def test_legacy_fixed_checkpoint_loads_without_connectivity_mode(small_graph, tmp_path):
    model = FlyController(small_graph)
    path = tmp_path / "legacy.pt"
    model.save(path)
    checkpoint = torch.load(path, weights_only=True)
    del checkpoint["connectivity_mode"]
    torch.save(checkpoint, path)
    assert FlyController.load(path, small_graph).edge_log_gain is None


def test_inference_connectivity_cache_preserves_actions_activity_and_gradients(small_graph):
    model = FlyController(small_graph, learn_edge_gains=True, readout_hidden=16).eval()
    inputs = torch.randn(8, 20)
    expected, activity = model.forward_with_activity(inputs)
    with torch.inference_mode():
        for _ in range(2):
            actual, cached_activity = model.forward_with_activity(inputs)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(cached_activity, activity, rtol=0, atol=0)
    model(inputs).square().mean().backward()
    assert model.edge_log_gain.grad.norm() > 0
    assert model.encoder.weight.grad.norm() > 0


def test_inference_connectivity_cache_reuses_matrix_and_tracks_mutations(small_graph, monkeypatch):
    model = FlyController(small_graph, learn_edge_gains=True).eval()
    inputs = torch.randn(20)
    original = model.effective_adjacency
    calls = []

    def measured_matrix():
        calls.append(True)
        return original()

    monkeypatch.setattr(model, "effective_adjacency", measured_matrix)
    with torch.no_grad():
        model(inputs)
        model(inputs)
        assert len(calls) == 1
        model.edge_log_gain.copy_(torch.randn_like(model.edge_log_gain))
        actual = model(inputs)
        assert len(calls) == 2
    torch.testing.assert_close(actual, model(inputs), rtol=0, atol=0)
    with torch.no_grad():
        model.adjacency.mul_(0.9)
        actual = model(inputs)
    torch.testing.assert_close(actual, model(inputs), rtol=0, atol=0)
    model.train()
    with torch.no_grad():
        before = len(calls)
        model(inputs)
        model(inputs)
        assert len(calls) == before + 2


def test_inference_connectivity_cache_invalidates_on_load_and_dtype_change(small_graph):
    model = FlyController(small_graph, learn_edge_gains=True).eval()
    inputs = torch.randn(20)
    with torch.inference_mode():
        model(inputs)
    other = FlyController(small_graph, learn_edge_gains=True)
    with torch.no_grad():
        other.edge_log_gain.copy_(torch.randn_like(other.edge_log_gain))
    model.load_state_dict(other.state_dict())
    with torch.inference_mode():
        actual = model(inputs)
    torch.testing.assert_close(actual, model(inputs), rtol=0, atol=0)
    model.double()
    with torch.inference_mode():
        actual = model(inputs.double())
    torch.testing.assert_close(actual, model(inputs.double()), rtol=0, atol=0)
    assert not any("inference_connectivity" in key for key in model.state_dict())


def test_controller_created_in_inference_mode_avoids_mutation_counter_cache(small_graph):
    with torch.inference_mode():
        model = FlyController(small_graph, learn_edge_gains=True).eval()
        inputs = torch.randn(20)
        first = model(inputs)
        model.edge_log_gain.copy_(torch.randn_like(model.edge_log_gain))
        second = model(inputs)
        assert model._inference_connectivity is None
        assert not torch.equal(first, second)


@pytest.mark.parametrize("gains", [False, True])
def test_nonlinear_readout_still_backpropagates_through_the_fly_graph(small_graph, tmp_path, gains):
    model = FlyController(small_graph, learn_edge_gains=gains, readout_hidden=16)
    observations = torch.randn(8, 20)
    output = model(observations)
    assert output.shape == (8, 2)
    assert torch.isfinite(output).all() and (output.abs() <= 1).all()
    output.square().mean().backward()
    assert model.encoder.weight.grad.norm() > 0
    assert model.readout[0].weight.grad.norm() > 0
    if gains:
        assert model.edge_log_gain.grad.norm() > 0
    path = tmp_path / "nonlinear.pt"
    model.save(path)
    restored = FlyController.load(path, small_graph)
    assert restored.readout_hidden == 16
    torch.testing.assert_close(restored(observations), output, rtol=0, atol=0)


def test_checkpoint_round_trip_and_graph_mismatch(small_graph, tmp_path):
    model = FlyController(small_graph)
    path = tmp_path / "controller.pt"
    model.save(path)
    restored = FlyController.load(path, small_graph)
    inputs = torch.randn(8, 20)
    torch.testing.assert_close(restored(inputs), model(inputs), rtol=0, atol=0)
    wrong_graph = replace(small_graph, weights=-small_graph.weights)
    with pytest.raises(ValueError, match="incompatible"):
        FlyController.load(path, wrong_graph)


@pytest.mark.parametrize(
    "key,value",
    [
        ("observation_size", 99),
        ("observation_size", 12),
        ("observation_schema", "legacy-nine-rays"),
        ("action_size", 3),
        ("propagation_steps", 1),
        ("checkpoint_version", 999),
    ],
)
def test_checkpoint_architecture_mismatch_is_rejected(small_graph, tmp_path, key, value):
    path = tmp_path / "controller.pt"
    FlyController(small_graph).save(path)
    state = torch.load(path, weights_only=True)
    state[key] = value
    torch.save(state, path)
    with pytest.raises(ValueError, match="incompatible"):
        FlyController.load(path, small_graph)


def test_checkpoint_cannot_lie_about_its_wiring(small_graph, tmp_path):
    model = FlyController(small_graph)
    model.adjacency.zero_()
    path = tmp_path / "controller.pt"
    model.save(path)
    with pytest.raises(ValueError, match="connectivity differs"):
        FlyController.load(path, small_graph)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_checkpoint_with_nonfinite_weights_is_rejected(small_graph, tmp_path, value):
    path = tmp_path / "controller.pt"
    FlyController(small_graph).save(path)
    checkpoint = torch.load(path, weights_only=True)
    checkpoint["state_dict"]["encoder.weight"][0, 0] = value
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="finite"):
        FlyController.load(path, small_graph)


@pytest.mark.parametrize("payload", [[], None, {"checkpoint_version": 2}])
def test_malformed_checkpoint_has_actionable_error(small_graph, tmp_path, payload):
    path = tmp_path / "controller.pt"
    torch.save(payload, path)
    with pytest.raises(ValueError, match="checkpoint|Checkpoint"):
        FlyController.load(path, small_graph)


@pytest.mark.parametrize("value", [None, [], {"adjacency": None}])
def test_malformed_checkpoint_state_has_actionable_error(small_graph, tmp_path, value):
    path = tmp_path / "controller.pt"
    FlyController(small_graph).save(path)
    checkpoint = torch.load(path, weights_only=True)
    checkpoint["state_dict"] = value
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="state|connectivity"):
        FlyController.load(path, small_graph)


@pytest.mark.parametrize("change", ["missing", "extra", "shape", "dtype", "not_tensor"])
def test_incompatible_checkpoint_tensors_are_rejected(small_graph, tmp_path, change):
    path = tmp_path / "controller.pt"
    FlyController(small_graph).save(path)
    checkpoint = torch.load(path, weights_only=True)
    state = checkpoint["state_dict"]
    if change == "missing":
        del state["encoder.bias"]
    elif change == "extra":
        state["unexpected"] = torch.zeros(1)
    elif change == "shape":
        state["encoder.bias"] = torch.zeros(1)
    elif change == "dtype":
        state["encoder.bias"] = state["encoder.bias"].to(torch.int64)
    else:
        state["encoder.bias"] = None
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="state"):
        FlyController.load(path, small_graph)


def test_real_graph_passes_checkpoint_acceptance_and_learns_synthetic_task():
    result = check_controller(load_graph())
    assert result["passed"], result
    assert all(result["checks"].values())
