from concurrent.futures import Future

import pytest
import torch

from flydriver.controller import FlyController
from flydriver.evaluation_workers import parallel_rollouts
from flydriver.learning import evaluate, full_lap_starts
from flydriver.resources import available_cpu_count
from flydriver.track import SHANGHAI_TRACK_ID


@pytest.fixture
def actor(tmp_path, small_graph):
    torch.set_num_threads(1)
    model = FlyController(small_graph, learn_edge_gains=True, readout_hidden=16)
    model.training_metadata["track_id"] = SHANGHAI_TRACK_ID
    path = tmp_path / "actor.pt"
    model.save(path)
    return path


@pytest.mark.skipif(available_cpu_count() < 2, reason="Requires two available CPUs")
def test_spawned_rollouts_preserve_serial_runs_order_and_all_driving_metrics(actor, small_graph):
    torch.manual_seed(347)
    serial = evaluate(small_graph, actor, runs=4, max_seconds=0.1)
    serial_rng = torch.random.get_rng_state()
    torch.manual_seed(347)
    parallel = evaluate(small_graph, actor, runs=4, max_seconds=0.1, workers=2)
    assert torch.equal(torch.random.get_rng_state(), serial_rng)
    assert parallel["inference_workers"] == 2
    assert [row["start"] for row in parallel["runs"]] == full_lap_starts(4)
    assert {
        k: v for k, v in parallel.items() if k not in ("wall_seconds", "inference_workers")
    } == {k: v for k, v in serial.items() if k not in ("wall_seconds", "inference_workers")}


@pytest.mark.skipif(available_cpu_count() < 2, reason="Requires two available CPUs")
def test_parallel_cancellation_returns_no_partial_score_and_releases_workers(actor, small_graph):
    calls = []

    def stop():
        calls.append(True)
        return len(calls) >= 3

    with pytest.raises(InterruptedError, match="no partial score"):
        evaluate(small_graph, actor, runs=4, workers=2, stop_requested=stop)
    # A new pool must be usable after cancellation, without inherited stop state.
    result = evaluate(small_graph, actor, runs=2, max_seconds=0.1, workers=2)
    assert len(result["runs"]) == 2


@pytest.mark.parametrize("workers", [0, -1, True, 1.5])
def test_invalid_evaluation_worker_counts_fail_before_loading(small_graph, workers):
    with pytest.raises(ValueError, match="workers"):
        evaluate(small_graph, None, workers=workers)


def test_parallel_worker_budget_and_early_stop_need_no_checkpoint(small_graph, tmp_path):
    with pytest.raises(ValueError, match="available logical CPUs"):
        parallel_rollouts(
            small_graph, tmp_path / "absent.pt", [{}], workers=available_cpu_count() + 1
        )
    with pytest.raises(InterruptedError, match="no partial score"):
        parallel_rollouts(
            small_graph, tmp_path / "absent.pt", [{}], workers=1, stop_requested=lambda: True
        )
    with pytest.raises(ValueError, match="learned controllers"):
        evaluate(small_graph, None, teacher=True, workers=2)


def test_parallel_results_cannot_be_attributed_to_changed_checkpoint(tmp_path, monkeypatch):
    from flydriver import evaluation_workers

    path = tmp_path / "checkpoint.pt"
    path.write_bytes(b"original")

    class Pool:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, function, start):
            future = Future()
            future.set_result({"start": start})
            path.write_bytes(b"changed during evaluation")
            return future

    monkeypatch.setattr(evaluation_workers, "ProcessPoolExecutor", Pool)
    with pytest.raises(ValueError, match="changed during driving"):
        parallel_rollouts(None, path, [{}], workers=1)
