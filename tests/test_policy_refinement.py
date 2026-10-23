import numpy as np
import pytest
import torch

from flydriver.controller import FlyController
from flydriver.learning import full_lap_starts
from scripts.refine_policy_bias import eligible, offsets, perturb_bias, robustness_starts


@pytest.mark.parametrize("hidden", [0, 8])
def test_refinement_only_changes_output_bias_and_has_bounded_action_effect(small_graph, hidden):
    torch.manual_seed(7)
    parent = FlyController(small_graph, readout_hidden=hidden, learn_edge_gains=True)
    original = {key: value.clone() for key, value in parent.state_dict().items()}
    child = perturb_bias(parent, 0.002, -0.01, 5855)
    expected_key = "readout.2.bias" if hidden else "readout.bias"
    for key, value in child.state_dict().items():
        torch.testing.assert_close(parent.state_dict()[key], original[key], rtol=0, atol=0)
        if key == expected_key:
            torch.testing.assert_close(value - original[key], torch.tensor([0.002, -0.01]))
        else:
            torch.testing.assert_close(value, original[key], rtol=0, atol=0)
    observations = torch.rand(100, 20)
    with torch.inference_mode():
        difference = abs(child(observations) - parent(observations))
    assert torch.all(difference[:, 0] <= 0.002001)
    assert torch.all(difference[:, 1] <= 0.010001)


@pytest.mark.parametrize("steering,pedal", [(float("nan"), 0), (0, float("inf")), (0.021, 0)])
def test_invalid_refinement_does_not_mutate_parent(small_graph, steering, pedal):
    with pytest.raises(ValueError, match="offsets"):
        perturb_bias(FlyController(small_graph), steering, pedal, 1)


def test_separate_robustness_gate_rejects_regression_and_canonical_ties():
    def result(distance, complete=0, lap_time=None):
        return {
            "completion_rate": complete,
            "mean_route_distance_reached_m": distance,
            "median_valid_lap_time_seconds": lap_time,
        }

    assert eligible(result(1200), result(1100), result(1163), result(1000))
    assert not eligible(result(1200), result(999), result(1163), result(1000))
    assert not eligible(result(1163), result(1100), result(1163), result(1000))
    assert eligible(result(5451, 1, 120), result(5451, 1, 125), result(1200), result(5451, 1, 130))


def test_robustness_starts_are_deterministic_distinct_and_candidates_are_unique():
    starts = robustness_starts()
    assert starts == robustness_starts() and len(starts) == 20
    assert starts != robustness_starts(20261026)
    assert all(start not in full_lap_starts() for start in starts)
    assert len(set(offsets())) == len(offsets()) == 20
    assert (0, 0) not in offsets()
    assert np.isfinite(np.asarray(offsets())).all()
