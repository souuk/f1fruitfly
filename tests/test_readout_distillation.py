from copy import deepcopy

import numpy as np
import torch

from flydriver.controller import FlyController
from flydriver.readout_refinement import distill_readout, refine_bounded_readout


def test_cached_distillation_escapes_saturation_preserves_core_and_reloads(small_graph, tmp_path):
    torch.manual_seed(4)
    parent = FlyController(small_graph, learn_edge_gains=True, readout_hidden=8).eval()
    with torch.no_grad():
        parent.readout[2].weight.zero_()
        parent.readout[2].bias.fill_(8)
    original = deepcopy(parent.state_dict())
    observations = torch.rand(128, 20)
    targets = torch.tensor([0.1, -0.2]).repeat(128, 1)
    completed = []
    [(child, fit)] = list(
        distill_readout(
            parent,
            observations,
            targets,
            np.repeat(np.arange(4), 32),
            snapshots=(100,),
            learning_rate=0.03,
            batch_size=32,
            on_epoch=completed.append,
        )
    )
    assert completed == list(range(1, 101))
    assert fit["train_samples"] == 96 and fit["validation_samples"] == 32
    assert all(torch.equal(value, parent.state_dict()[key]) for key, value in original.items())
    for key, value in original.items():
        if not key.startswith("readout."):
            assert torch.equal(value, child.state_dict()[key])
    with torch.inference_mode():
        before = parent(observations)
        after = child(observations)
    assert ((after - targets) ** 2).mean() < ((before - targets) ** 2).mean() / 10
    path = tmp_path / "child.pt"
    child.save(path)
    restored = FlyController.load(path, small_graph)
    with torch.inference_mode():
        assert torch.equal(restored(observations), after)


def test_trusted_fit_bounds_recorded_logit_changes_and_freezes_disabled_steering(small_graph):
    torch.manual_seed(7)
    parent = FlyController(small_graph, readout_hidden=8).eval()
    obs = torch.rand(128, 20)
    targets = torch.tensor([1.0, -1.0]).repeat(128, 1)
    child, fit = refine_bounded_readout(parent, obs, targets, logit_limits=(0, 0.01), ridge=1e-5)
    with torch.inference_mode():
        original = parent.readout(parent._propagate(obs)[0])
        actual = child.readout(child._propagate(obs)[0])
    assert torch.equal(original[:, 0], actual[:, 0])
    assert float((original[:, 1] - actual[:, 1]).abs().max()) <= 0.010001
    assert fit["source_max_abs_logit_change"][1] <= 0.010001
    for key, value in parent.state_dict().items():
        if key not in ("readout.2.weight", "readout.2.bias"):
            assert torch.equal(value, child.state_dict()[key])
