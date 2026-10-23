import hashlib
import json
import runpy
import statistics
from pathlib import Path

import numpy as np
import pytest

from flydriver.best_policy import EVALUATION_PROTOCOL, BestPolicyStore
from flydriver.controller import FlyController
from flydriver.learning import DATA_VERSION, full_lap_starts, train_imitation
from flydriver.sensing import OBSERVATION_SCHEMA
from flydriver.track import SHANGHAI_TRACK_ID


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measured(path, graph, distance=1000.0, *, complete=0, lap_time=120.0):
    runs = [
        {
            "start": start,
            "lap_complete": index < complete,
            "lap_time_seconds": lap_time if index < complete else None,
            "route_distance_reached_m": 5451.0 if index < complete else distance,
        }
        for index, start in enumerate(full_lap_starts(10))
    ]
    return {
        "track_id": SHANGHAI_TRACK_ID,
        "graph_id": graph.graph_id,
        "checkpoint_sha256": digest(path),
        "driver": "learned_sensor_only",
        "task": "full_laps",
        "max_seconds": 600,
        "runs": runs,
        "completion_rate": complete / 10,
        "mean_route_distance_reached_m": statistics.mean(
            r["route_distance_reached_m"] for r in runs
        ),
        "median_valid_lap_time_seconds": lap_time if complete else None,
    }


@pytest.fixture
def best_store(tmp_path, small_graph):
    checkpoint = tmp_path / "bundle/imitation.pt"
    model = FlyController(small_graph)
    model.training_metadata = {"track_id": SHANGHAI_TRACK_ID, "selected_epoch": 225}
    model.save(checkpoint)
    state = {
        "version": 1,
        "track_id": SHANGHAI_TRACK_ID,
        "graph_id": small_graph.graph_id,
        "checkpoint_sha256": digest(checkpoint),
        "selected_global_epoch": 225,
        "epochs_trained": 500,
        "evaluation_protocol": EVALUATION_PROTOCOL,
        "evaluation": measured(checkpoint, small_graph),
    }
    bundled_state = checkpoint.with_suffix(".json")
    bundled_state.write_text(json.dumps(state), encoding="utf-8")
    return BestPolicyStore(
        small_graph,
        tmp_path / "artifacts/best-fly.json",
        bundled_checkpoint=checkpoint,
        bundled_state=bundled_state,
    )


def reopen(store):
    return BestPolicyStore(
        store.graph,
        store.path,
        bundled_checkpoint=store.bundled_checkpoint,
        bundled_state=store.bundled_state,
    )


def candidate(store, tmp_path, name="candidate.pt"):
    model = FlyController(store.graph)
    model.training_metadata["track_id"] = SHANGHAI_TRACK_ID
    path = tmp_path / name
    model.save(path)
    return path


def test_best_snapshot_survives_worse_runs_and_original_file_changes(best_store, tmp_path):
    source = candidate(best_store, tmp_path)
    with best_store.training_session():
        best_store.record_epoch(871)
        assert best_store.consider(source, measured(source, best_store.graph, 1500), 871)
        winner = best_store.checkpoint
        winner_hash = digest(winner)
        best_store.record_epoch(1000)
        assert not best_store.consider(source, measured(source, best_store.graph, 500), 1000)
    source.write_bytes(b"later training overwrote the experiment output")
    restored = reopen(best_store)
    assert restored.state["selected_global_epoch"] == 871
    assert restored.state["epochs_trained"] == 1000
    assert digest(restored.checkpoint) == winner_hash


def test_valid_laps_outrank_distance_then_faster_median_wins_and_ties_stay(best_store, tmp_path):
    source = candidate(best_store, tmp_path)
    with best_store.training_session():
        best_store.record_epoch(501)
        assert best_store.consider(source, measured(source, best_store.graph, 0, complete=1), 501)
        best_store.record_epoch(502)
        faster = measured(source, best_store.graph, 0, complete=1, lap_time=110)
        assert best_store.consider(source, faster, 502)
        best_store.record_epoch(503)
        assert not best_store.consider(source, faster, 503)
    assert reopen(best_store).state["selected_global_epoch"] == 502


def test_readers_keep_valid_snapshots_during_promotion(best_store, tmp_path):
    source = candidate(best_store, tmp_path)
    with best_store.training_session():
        reader = reopen(best_store)
        old_path, old_hash = reader.checkpoint, digest(reader.checkpoint)
        best_store.record_epoch(501)
        best_store.consider(source, measured(source, best_store.graph, 1500), 501)
        assert digest(old_path) == old_hash
        assert digest(reopen(best_store).checkpoint) == digest(source)


def test_another_writer_is_rejected_and_interrupt_releases_lock(best_store):
    other = reopen(best_store)
    with pytest.raises(KeyboardInterrupt), best_store.training_session():
        best_store.record_epoch(501)
        with pytest.raises(ValueError, match="Another training session"), other.training_session():
            pass
        raise KeyboardInterrupt
    with other.training_session():
        assert other.state["epochs_trained"] == 501


@pytest.mark.parametrize(
    "outcome", ["accept", "reject", "interrupt", "validation_failure", "stale_resume"]
)
def test_isolated_curriculum_preserves_global_epochs_and_gates_promotion(
    best_store, tmp_path, monkeypatch, outcome
):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    main = runpy.run_path("scripts/train_curriculum_trial.py")["main"]
    namespace = main.__globals__
    original_hash = best_store.state["checkpoint_sha256"]
    output = tmp_path / "trial"
    monkeypatch.setattr(
        "sys.argv",
        ["trial", "--dataset", "unused.npz", "--output", str(output), "--teacher-mix", "0.5"],
    )

    def store_factory(graph, *args, **kwargs):
        return BestPolicyStore(graph, *args, **kwargs) if args or kwargs else best_store

    def train(data, checkpoint, graph, **kwargs):
        assert kwargs["teacher_mix"] == 0.5
        assert best_store.state["checkpoint_sha256"] == original_hash
        trial = kwargs["best_policy_store"]
        source = candidate(best_store, tmp_path)
        trial.record_epoch(503)
        trial.consider(source, measured(source, graph, 1500), 502)
        assert best_store.state["checkpoint_sha256"] == original_hash
        if outcome == "interrupt":
            raise KeyboardInterrupt
        report = {
            "best_saved_checkpoint": str(trial.checkpoint),
            "best_saved_global_epoch": trial.state["selected_global_epoch"],
        }
        (output / "candidate.json").write_text(json.dumps(report))
        return report

    def validation(job):
        if outcome in ("validation_failure", "stale_resume"):
            raise RuntimeError("validation failed")
        path = Path(job[0])
        return measured(
            path,
            best_store.graph,
            900 if path.name == "initial.pt" else 901 if outcome == "accept" else 899,
        )

    monkeypatch.setitem(namespace, "load_graph", lambda: best_store.graph)
    monkeypatch.setitem(namespace, "BestPolicyStore", store_factory)
    monkeypatch.setitem(namespace, "train_imitation", train)
    monkeypatch.setitem(namespace, "measured_evaluation", validation)
    monkeypatch.setitem(namespace, "training_thread_count", lambda **kwargs: 2)
    restored_threads = []
    monkeypatch.setattr("torch.set_num_threads", restored_threads.append)
    if outcome == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            main()
    elif outcome in ("validation_failure", "stale_resume"):
        with pytest.raises(RuntimeError, match="validation failed"):
            main()
        monkeypatch.setitem(
            namespace,
            "train_imitation",
            lambda *a, **kw: pytest.fail("A validation restart must not repeat training"),
        )
        monkeypatch.setattr("sys.argv", ["trial", "--validate-only", "--output", str(output)])
        monkeypatch.setitem(
            namespace,
            "measured_evaluation",
            lambda job: measured(
                Path(job[0]), best_store.graph, 900 if Path(job[0]).name == "initial.pt" else 901
            ),
        )
        if outcome == "stale_resume":
            newer = candidate(best_store, tmp_path, "newer.pt")
            with best_store.training_session():
                best_store.record_epoch(504)
                best_store.consider(newer, measured(newer, best_store.graph, 1600), 504)
            with pytest.raises(ValueError, match="incumbent changed"):
                main()
            assert reopen(best_store).state["selected_global_epoch"] == 504
            assert restored_threads[-1] == 2
            return
        main()
    else:
        main()
    reloaded = reopen(best_store)
    assert reloaded.state["epochs_trained"] == 503
    assert (reloaded.state["checkpoint_sha256"] != original_hash) == (
        outcome in ("accept", "validation_failure")
    )
    assert restored_threads[-1] == 2
    with reloaded.training_session():
        pass  # Both nested writer locks must be released, including on interruption.


def test_a_better_bundled_release_is_used_without_rewinding_local_epochs(best_store):
    with best_store.training_session():
        best_store.record_epoch(1500)
    upgraded = FlyController(best_store.graph)
    upgraded.training_metadata["track_id"] = SHANGHAI_TRACK_ID
    upgraded.save(best_store.bundled_checkpoint)
    state = json.loads(best_store.bundled_state.read_text())
    state.update(
        checkpoint_sha256=digest(best_store.bundled_checkpoint),
        selected_global_epoch=871,
        epochs_trained=1000,
        evaluation=measured(best_store.bundled_checkpoint, best_store.graph, 1800),
    )
    best_store.bundled_state.write_text(json.dumps(state), encoding="utf-8")
    restored = reopen(best_store)
    assert restored.state["selected_global_epoch"] == 871
    assert restored.state["epochs_trained"] == 1500
    assert restored.checkpoint == best_store.bundled_checkpoint


@pytest.mark.parametrize("change", ["hash", "track", "protocol", "aggregate", "starts"])
def test_incompatible_or_corrupt_records_fail_instead_of_selecting_a_different_model(
    best_store, change
):
    with best_store.training_session():
        pass
    state = json.loads(best_store.path.read_text())
    if change == "hash":
        state["checkpoint_sha256"] = "0" * 64
    elif change == "track":
        state["track_id"] = "other"
    elif change == "protocol":
        state["evaluation_protocol"]["runs"] = 3
    elif change == "aggregate":
        state["evaluation"]["mean_route_distance_reached_m"] = 2000
    else:
        state["evaluation"]["runs"][0]["start"] = {"start_gate": 4}
    best_store.path.write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises((ValueError, OSError)):
        reopen(best_store)


@pytest.fixture
def tiny_demos(tmp_path, small_graph):
    rng = np.random.default_rng(37)
    path = tmp_path / "demos.npz"
    np.savez(
        path,
        observations=rng.uniform(0, 1, (128, 20)).astype(np.float32),
        actions=np.tile([0.15, 0.4], (128, 1)).astype(np.float32),
        episodes=np.repeat(np.arange(4), 32),
        metadata=json.dumps(
            {
                "data_version": DATA_VERSION,
                "graph_id": small_graph.graph_id,
                "track_id": SHANGHAI_TRACK_ID,
                "observation_schema": OBSERVATION_SCHEMA,
            }
        ),
    )
    return path


def test_continued_training_keeps_incumbent_when_all_epochs_regress(
    best_store,
    tiny_demos,
    tmp_path,
    monkeypatch,
):
    from flydriver import learning

    calls = []

    def evaluate(graph, path, **kwargs):
        calls.append(kwargs)
        return measured(path, graph, 500)

    monkeypatch.setattr(learning, "evaluate", evaluate)
    output = tmp_path / "output.pt"
    with best_store.training_session():
        incumbent = digest(best_store.checkpoint)
        result = train_imitation(
            tiny_demos,
            output,
            best_store.graph,
            epochs=2,
            initial_checkpoint=best_store.checkpoint,
            driving_selection=True,
            evaluation_interval=1,
            best_policy_store=best_store,
        )
    assert digest(output) == digest(reopen(best_store).checkpoint) == incumbent
    assert result["selected_epoch"] == 0
    assert result["selected_global_epoch"] == 225
    assert result["global_epochs_trained"] == 502
    assert all(call["runs"] == 10 and call["max_seconds"] == 600 for call in calls)


@pytest.mark.parametrize("target", ["bundled", "manifest_sidecar", "snapshot"])
def test_training_outputs_cannot_overwrite_the_best_store(best_store, tiny_demos, target):
    with best_store.training_session():
        output = {
            "bundled": best_store.bundled_checkpoint,
            "manifest_sidecar": best_store.path.with_suffix(".pt"),
            "snapshot": best_store.checkpoint,
        }[target]
        with pytest.raises(ValueError, match="best-fly record"):
            train_imitation(
                tiny_demos,
                output,
                best_store.graph,
                epochs=1,
                initial_checkpoint=best_store.checkpoint,
                best_policy_store=best_store,
            )


def test_training_promotes_an_improvement_and_future_sessions_continue_the_counter(
    best_store,
    tiny_demos,
    tmp_path,
    monkeypatch,
):
    from flydriver import learning

    distances = iter([500, 1500, 100])
    monkeypatch.setattr(
        learning, "evaluate", lambda graph, path, **kw: measured(path, graph, next(distances))
    )
    with best_store.training_session():
        result = train_imitation(
            tiny_demos,
            tmp_path / "first.pt",
            best_store.graph,
            epochs=2,
            initial_checkpoint=best_store.checkpoint,
            driving_selection=True,
            evaluation_interval=1,
            best_policy_store=best_store,
        )
        winning_hash = digest(best_store.checkpoint)
    assert result["selected_epoch"] == 2
    assert result["selected_global_epoch"] == result["best_saved_global_epoch"] == 502
    selected = FlyController.load(best_store.checkpoint, best_store.graph)
    assert selected.training_metadata["selected_global_epoch"] == 502
    continued = reopen(best_store)
    with continued.training_session():
        second = train_imitation(
            tiny_demos,
            tmp_path / "second.pt",
            continued.graph,
            epochs=1,
            initial_checkpoint=continued.checkpoint,
            driving_selection=True,
            best_policy_store=continued,
        )
    assert second["global_epoch_offset"] == 502
    assert second["global_epochs_trained"] == 503
    assert second["best_saved_global_epoch"] == 502
    assert digest(reopen(continued).checkpoint) == winning_hash


def test_loss_only_output_cannot_replace_a_better_driver(
    best_store, tiny_demos, tmp_path, monkeypatch
):
    from flydriver import learning

    monkeypatch.setattr(learning, "evaluate", lambda graph, path, **kw: measured(path, graph, 100))
    with best_store.training_session():
        incumbent = digest(best_store.checkpoint)
        train_imitation(
            tiny_demos,
            tmp_path / "loss.pt",
            best_store.graph,
            epochs=1,
            initial_checkpoint=best_store.checkpoint,
            driving_selection=False,
            best_policy_store=best_store,
        )
    assert digest(reopen(best_store).checkpoint) == incumbent


def test_interrupt_keeps_the_last_completed_promotion(
    best_store, tiny_demos, tmp_path, monkeypatch
):
    from flydriver import learning

    calls = 0

    def evaluate(graph, path, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt
        return measured(path, graph, 1500)

    monkeypatch.setattr(learning, "evaluate", evaluate)
    with pytest.raises(KeyboardInterrupt), best_store.training_session():
        train_imitation(
            tiny_demos,
            tmp_path / "interrupted.pt",
            best_store.graph,
            epochs=2,
            initial_checkpoint=best_store.checkpoint,
            driving_selection=True,
            evaluation_interval=1,
            best_policy_store=best_store,
        )
    restored = reopen(best_store)
    assert restored.state["selected_global_epoch"] == 501
    assert restored.state["epochs_trained"] == 502
