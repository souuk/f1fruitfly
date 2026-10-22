from pathlib import Path

import numpy as np
import pytest

from flydriver.graph import ARRAY_NAMES, load_graph
from flydriver.prepare import prepare_data, select_neurons
from flydriver.sources import SOURCE_FILES, SOURCE_REVISION


def test_expansion_uses_strongest_frontier_and_exact_id_ties():
    ids = np.array([2**60 + 90, 2**60 + 10, 2**60 + 20, 2**60 + 30])
    pre, post, weights = np.array([0, 0, 1, 2]), np.array([1, 2, 3, 3]), np.array([5, 5, 2, 2])
    selected = select_neurons(ids, pre, post, weights, 3)
    np.testing.assert_array_equal(selected, [0, 1, 2])
    permutation = np.array([3, 1, 2, 0])
    np.testing.assert_array_equal(
        select_neurons(ids, pre[permutation], post[permutation], weights[permutation], 3), selected
    )


def test_root_ties_use_smallest_neuron_id():
    selected = select_neurons(np.array([90, 10]), np.array([0]), np.array([1]), np.array([-5]), 2)
    np.testing.assert_array_equal(selected, [1, 0])


def test_disconnected_population_fails_instead_of_inventing_edges():
    with pytest.raises(ValueError, match="component has only 2"):
        select_neurons(np.array([1, 2, 3]), np.array([0]), np.array([1]), np.array([5]), 3)


@pytest.mark.parametrize("count", [0, 1, 5])
def test_invalid_neuron_counts_are_rejected(count):
    with pytest.raises(ValueError, match="Neuron count"):
        select_neurons(np.arange(4), np.array([0]), np.array([1]), np.array([1]), count)


def test_small_source_extraction_keeps_original_directed_edges(monkeypatch, tmp_path):
    import pandas as pd

    ids = np.array([2**60 + 90, 2**60 + 10, 2**60 + 20, 2**60 + 30])
    completeness = tmp_path / "neurons.csv"
    connectivity = tmp_path / "edges.parquet"
    pd.DataFrame({"Completed": [True] * 4}, index=ids).to_csv(completeness)
    pd.DataFrame(
        {
            "Presynaptic_Index": [0, 0, 1, 2],
            "Postsynaptic_Index": [1, 2, 3, 3],
            "Connectivity": [5, 5, 2, 2],
            "Excitatory x Connectivity": [5, -5, 2, 2],
        }
    ).to_parquet(connectivity)
    monkeypatch.setattr(
        "flydriver.prepare.fetch_sources",
        lambda *a, **kw: (
            {"Completeness_783.csv": completeness, "Connectivity_783.parquet": connectivity},
            [],
        ),
    )
    graph = prepare_data(tmp_path / "selected.npz", tmp_path, count=3)
    np.testing.assert_array_equal(graph.neuron_ids, ids[:3])
    np.testing.assert_array_equal(graph.pre, [0, 0])
    np.testing.assert_array_equal(graph.post, [1, 2])
    np.testing.assert_array_equal(graph.weights, [5, -5])
    np.testing.assert_array_equal(graph.synapse_counts, [5, 5])


@pytest.mark.integration
def test_real_source_extraction_reproduces_bundled_artifact_twice(tmp_path):
    cache = Path(__file__).resolve().parents[1] / "data" / "raw"
    if not all((cache / SOURCE_REVISION / source.name).exists() for source in SOURCE_FILES):
        pytest.skip(
            "Full upstream cache is absent; run prepare-data first for integration coverage"
        )
    bundled = load_graph()
    outputs = [tmp_path / "first.npz", tmp_path / "second.npz"]
    for output in outputs:
        rebuilt = prepare_data(output, cache, offline=True)
        assert rebuilt.graph_id == bundled.graph_id
        for key in ARRAY_NAMES:
            np.testing.assert_array_equal(getattr(rebuilt, key), getattr(bundled, key))
    assert outputs[0].read_bytes() == outputs[1].read_bytes()
    assert (
        outputs[0].with_suffix(".json").read_bytes() == outputs[1].with_suffix(".json").read_bytes()
    )
