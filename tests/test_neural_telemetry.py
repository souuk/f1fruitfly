import numpy as np
import pytest
import torch

from flydriver.controller import FlyController
from flydriver.environment import DrivingEnv
from flydriver.graph import load_graph
from flydriver.telemetry import NeuralTelemetry
from flydriver.viewer import RaceView


def test_real_controller_activity_reaches_the_viewer_and_manual_clears_it():
    torch.manual_seed(7)
    graph = load_graph()
    controller = FlyController(graph)
    env = DrivingEnv()
    observation, _ = env.reset()
    with torch.no_grad():
        _, history = controller.forward_with_activity(torch.from_numpy(observation))
    snapshot = NeuralTelemetry(graph.graph_id, history[-1].numpy())
    view = RaceView(headless=True)
    view.draw(env, neural=snapshot)
    np.testing.assert_array_equal(view.neuron_ids, graph.neuron_ids)
    np.testing.assert_array_equal(view.neural_activity, history[-1].numpy())
    assert np.any(view.neural_activity != 0)
    assert view.neural_mode == "policy"
    count = len(view.neural_history)
    view.draw(env, neural=snapshot)
    assert len(view.neural_history) == count  # Rendering alone creates no activity samples.
    view.draw(env)
    assert view.neural_mode == "manual"
    assert not view.neural_activity.any()
    assert not np.asarray(view.neural_history).any()
    assert view.neural_updates == view.neural_loss == view.neural_reward == 0
    view.close()


def test_training_samples_follow_updates_even_when_car_is_stationary_and_reset_history():
    env = DrivingEnv()
    env.reset()
    view = RaceView(headless=True)
    for update in range(3):
        sample = NeuralTelemetry(
            view.graph_id,
            np.full(len(view.neuron_ids), update / 10),
            mode="training",
            updates=update,
            reward=-1.25,
            loss=0.1,
        )
        view.draw(env, neural=sample)
    assert len(view.neural_history) == 3
    assert view.neural_updates == 2
    assert view.neural_reward == -1.25
    assert view.neural_loss == 0.1
    env.step([0, 1])
    view.draw(env, neural=sample)
    env.reset()
    view.draw(env, neural=sample)
    assert len(view.neural_history) == 1
    view.close()


@pytest.mark.parametrize("wrong_graph, count", [(True, 256), (False, 128)])
def test_viewer_rejects_mismatched_graph_or_node_count(wrong_graph, count):
    env = DrivingEnv()
    env.reset()
    view = RaceView(headless=True)
    snapshot = NeuralTelemetry("wrong" if wrong_graph else view.graph_id, np.zeros(count))
    with pytest.raises(ValueError, match="match the viewer's graph"):
        view.draw(env, neural=snapshot)
    view.close()


@pytest.mark.parametrize("values", [[], [[0]], [np.nan], [np.inf], [1.1]])
def test_invalid_activity_cannot_be_displayed_as_real_telemetry(values):
    with pytest.raises(ValueError, match="activity"):
        NeuralTelemetry("graph", values)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"updates": -1},
        {"updates": 1.5},
        {"updates": True},
        {"reward": np.inf},
        {"loss": np.nan},
        {"loss": -1},
        {"mode": "manual"},
    ],
)
def test_invalid_training_metrics_are_rejected(kwargs):
    with pytest.raises(ValueError):
        NeuralTelemetry("graph", np.zeros(256), **kwargs)


def test_snapshot_owns_immutable_activity_instead_of_aliasing_a_training_buffer():
    values = np.full(256, 0.25)
    sample = NeuralTelemetry("graph", values)
    values[:] = 0
    assert (sample.activity == 0.25).all()
    with pytest.raises(ValueError):
        sample.activity[0] = 0
