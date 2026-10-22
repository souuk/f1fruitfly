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


def test_rounds_and_readout_are_continuous_validated_snapshots():
    rounds = np.full((3, 256), 0.00125, dtype=np.float32)
    sample = NeuralTelemetry("graph", rounds[-1], round_activity=rounds, readout=[0.137, -0.294])
    assert sample.round_activity[-1, 0] == pytest.approx(0.00125)
    assert sample.readout[0] == pytest.approx(0.137)
    rounds[:] = 0
    assert sample.round_activity.any()
    with pytest.raises(ValueError, match="Final propagation"):
        NeuralTelemetry("graph", np.ones(256), round_activity=rounds)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"round_activity": np.zeros((2, 256))},
        {"readout": [np.nan, 0]},
        {"readout": [0, 2]},
        {"round_activity": np.full((3, 256), np.inf)},
    ],
)
def test_invalid_extra_traces_are_rejected(kwargs):
    with pytest.raises(ValueError):
        NeuralTelemetry("graph", np.zeros(256), **kwargs)


def test_probe_reads_real_inputs_without_mutating_weights_rng_or_driving():
    from flydriver.probe import NeuralProbe

    state = torch.random.get_rng_state().clone()
    probe = NeuralProbe()
    torch.testing.assert_close(torch.random.get_rng_state(), state, rtol=0, atol=0)
    env = DrivingEnv()
    obs, _ = env.reset()
    before = env.car.position.copy()
    weights = {name: value.clone() for name, value in probe.controller.state_dict().items()}
    sample = probe.observe(obs)
    changed = obs.copy()
    changed[0] *= 0.1
    later = probe.observe(changed)
    assert sample.mode == "probe"
    assert sample.round_activity.shape == (3, 256)
    assert not np.array_equal(later.activity, sample.activity)
    np.testing.assert_array_equal(env.car.position, before)
    assert env.ticks == 0
    assert sample.updates == sample.reward == sample.loss == 0
    for name, value in probe.controller.state_dict().items():
        torch.testing.assert_close(value, weights[name], rtol=0, atol=0)


def test_graph_scale_exposes_small_real_variations_without_changing_data():
    from flydriver.viewer import signal_limits

    values = np.array([0.00120, 0.00125, 0.00130])
    low, high = signal_limits(values)
    assert 0 < low < values.min() < values.max() < high < 0.002
    assert signal_limits(np.zeros(10), symmetric=True) == (-1, 1)


def test_loaded_policy_snapshot_contains_its_actual_driving_command(small_graph):
    from flydriver.controller import FlyController
    from flydriver.probe import NeuralProbe

    controller = FlyController(small_graph).eval()
    observation = np.full(20, 0.2, dtype=np.float32)
    sample = NeuralProbe(controller).observe(observation)
    with torch.inference_mode():
        expected = controller(torch.from_numpy(observation)).numpy()
    assert sample.mode == "policy"
    np.testing.assert_array_equal(sample.readout, expected)
    assert sample.updates == sample.reward == sample.loss == 0
