import json
from pathlib import Path

import numpy as np
import pygame
import pytest
import torch

from flydriver.brain import ATLAS_PATH, load_atlas, project_brain
from flydriver.controller import FlyController
from flydriver.environment import DrivingEnv
from flydriver.graph import load_graph
from flydriver.probe import NeuralProbe
from flydriver.telemetry import NeuralTelemetry
from flydriver.viewer import RaceView, circuit_rotation


def test_atlas_uses_real_graph_order_and_distinguishes_anchors_from_somata():
    graph = load_graph()
    atlas = load_atlas(graph)
    assert [cell["id"] for cell in atlas.neurons] == list(map(str, graph.neuron_ids))
    assert sum(cell["coordinate_kind"] == "soma" for cell in atlas.neurons) == 251
    assert sum(cell["coordinate_kind"] == "anchor" for cell in atlas.neurons) == 5
    assert atlas.context.shape == (2200, 3)
    assert not atlas.positions.flags.writeable
    # Coordinates are physical micrometers, including the anisotropic voxel conversion.
    cell = next(cell for cell in atlas.neurons if cell["id"] == "720575940637656974")
    np.testing.assert_allclose(cell["position_um"], [129520 * 0.004, 90552 * 0.004, 3927 * 0.04])


def test_atlas_rejects_modified_coordinates_and_other_graphs(tmp_path, small_graph):
    artifact = json.loads(ATLAS_PATH.read_text())
    artifact["neurons"][0]["position_um"][0] += 1
    path = tmp_path / "atlas.json"
    path.write_text(json.dumps(artifact))
    with pytest.raises(ValueError, match="integrity"):
        load_atlas(load_graph(), path)
    with pytest.raises(ValueError, match="graph"):
        load_atlas(small_graph)


def test_orbit_is_true_3d_rotation_and_preserves_distances():
    points = np.array([[1.0, 2.0, 3.0], [5.0, -1.0, 8.0]])
    rotated = project_brain(points, [0, 0, 0], 0.7, -0.3)
    assert not np.allclose(rotated, points)
    np.testing.assert_allclose(np.linalg.norm(rotated, axis=1), np.linalg.norm(points, axis=1))
    np.testing.assert_allclose(
        np.linalg.norm(rotated[1] - rotated[0]), np.linalg.norm(points[1] - points[0])
    )


@pytest.mark.parametrize("hidden", [0, 12, 128])
@pytest.mark.parametrize("edge_gains", [False, True])
def test_decision_terms_reconstruct_actual_readout_without_changing_actions(
    small_graph, hidden, edge_gains
):
    torch.manual_seed(17)
    controller = FlyController(small_graph, readout_hidden=hidden, learn_edge_gains=edge_gains)
    probe = NeuralProbe(controller)
    for observation in (np.zeros(20, dtype=np.float32), np.linspace(-1, 1, 20, dtype=np.float32)):
        before = {name: value.clone() for name, value in controller.state_dict().items()}
        with torch.inference_mode():
            action = controller(torch.from_numpy(observation)).numpy()
            baseline = controller.readout(torch.zeros(small_graph.node_count)).numpy()
        sample = probe.observe(observation)
        np.testing.assert_array_equal(sample.readout, action)
        logits = sample.readout_baseline + sample.readout_contributions.sum(axis=0)
        np.testing.assert_allclose(np.tanh(logits), action, atol=2e-6)
        np.testing.assert_allclose(sample.readout_baseline, baseline, atol=2e-6)
        post, pre = controller.edge_rows, controller.edge_columns
        with torch.inference_mode():
            weights = controller.effective_adjacency()[post, pre].numpy()
        np.testing.assert_allclose(sample.edge_messages, weights * sample.round_activity[-2, pre])
        np.testing.assert_allclose(
            sample.sensory_drive, controller.encoder.weight.detach().numpy() * observation
        )
        for name, value in controller.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"readout_contributions": np.zeros((256, 2))},
        {"readout_baseline": np.zeros(2)},
        {
            "readout_contributions": np.zeros((256, 2)),
            "readout_baseline": np.ones(2),
            "readout": [0, 0],
        },
        {"sensory_drive": np.zeros((256, 19))},
        {"edge_messages": [[0.1]]},
        {"edge_messages": [np.nan]},
    ],
)
def test_invalid_decision_diagnostics_cannot_be_presented_as_live_data(kwargs):
    with pytest.raises(ValueError):
        NeuralTelemetry("graph", np.zeros(256), **kwargs)


@pytest.mark.parametrize("size", [(1440, 900), (1024, 720), (1000, 700)])
def test_brain_selection_orbit_pause_and_manual_reset(size):
    env = DrivingEnv()
    observation, _ = env.reset()
    probe = NeuralProbe()
    view = RaceView(*size, headless=True)
    view.draw(env, neural=probe.observe(observation))
    assert view.brain.rect.right == view.stage
    assert view.brain.plot.right < view.stage
    assert view.brain.plot.bottom < view.height
    point = view.brain.points[view.brain.pick(view.brain.points[0])]
    view.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=point))
    view.handle(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=point))
    assert view.brain.selected is not None
    old_yaw = view.brain.yaw
    view.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=point))
    view.handle(pygame.event.Event(pygame.MOUSEMOTION, rel=(30, 10), pos=point + [30, 10]))
    view.handle(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=point + [30, 10]))
    assert view.brain.yaw != old_yaw
    observation, *_ = env.step([0, 1])
    snapshot = probe.observe(observation)
    view.draw(env, neural=snapshot)
    before, delta = view.pixels(), view.neural_delta.copy()
    view.draw(env, neural=snapshot)
    np.testing.assert_array_equal(view.pixels(), before)
    np.testing.assert_array_equal(view.neural_delta, delta)
    view.draw(env)
    assert not view.neural_activity.any() and not view.neural_delta.any()
    assert view.neural_messages is view.neural_contributions is None
    view.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_b))
    assert view.brain.selected is None and view.brain.zoom == 1.15
    view.close()
    env.close()


def test_f1_camera_orientation_keeps_track_identity_and_distances():
    import hashlib

    from flydriver.track import SHANGHAI_TRACK_ID, Track

    track = Track.shanghai()
    original = track.identity_bytes()
    rotation = circuit_rotation(track)
    begin, end = track.sample(np.array([4000, 4600]))[0] @ rotation.T
    assert end[0] < begin[0]
    assert end[1] == pytest.approx(begin[1], abs=1e-9)
    assert np.linalg.det(rotation) == pytest.approx(1)  # Rotation, never reflection.
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(2), atol=1e-15)
    assert track.identity_bytes() == original
    assert hashlib.sha256(original).hexdigest() == SHANGHAI_TRACK_ID


def test_runner_records_every_decision_when_multiple_actions_share_a_frame(monkeypatch):
    from flydriver import viewer

    # Force two real environment decisions per bounded headless rendered frame.
    monkeypatch.setattr(viewer, "ACTION_HZ", 120)
    histories, samples, deltas = [], [], []
    observe, draw = NeuralProbe.observe, RaceView.draw

    def observe_each(probe, observation):
        sample = observe(probe, observation)
        samples.append(sample)
        return sample

    def draw_each(view, env, **kwargs):
        draw(view, env, **kwargs)
        histories.append(len(view.neural_history))
        deltas.append(view.neural_delta.copy())

    monkeypatch.setattr(NeuralProbe, "observe", observe_each)
    monkeypatch.setattr(RaceView, "draw", draw_each)
    viewer.run_manual(headless=True, frames=3, checkpoint=Path("src/flydriver/assets/imitation.pt"))
    assert histories == [2, 4, 6]
    np.testing.assert_array_equal(deltas[-1], samples[-1].activity - samples[-2].activity)


def test_reset_keeps_multiple_neural_decisions_before_the_first_new_frame():
    env = DrivingEnv()
    probe = NeuralProbe()
    view = RaceView(headless=True)
    observation, _ = env.reset()
    for _ in range(20):
        observation, *_ = env.step([0, 1])
    view.draw(env, neural=probe.observe(observation))
    old_rendered_tick = view.last_tick
    env.reset()
    samples = []
    for _ in range(2):
        observation, *_ = env.step([0, 1])
        sample = probe.observe(observation)
        samples.append(sample)
        view._update_neurons(env, sample)
    assert env.ticks < old_rendered_tick  # Render state intentionally lags ingestion.
    assert len(view.neural_history) == 2
    np.testing.assert_array_equal(view.neural_delta, samples[-1].activity - samples[-2].activity)
    view.draw(env, neural=samples[-1])
    assert len(view.neural_history) == 2
    np.testing.assert_array_equal(view.neural_delta, samples[-1].activity - samples[-2].activity)
    view.close()
    env.close()
