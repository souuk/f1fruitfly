import json
from dataclasses import replace

import numpy as np
import pytest

from flydriver.graph import ARRAY_NAMES, load_graph, save_graph


def test_incoming_normalization_preserves_direction_and_sign(small_graph):
    matrix = small_graph.adjacency()
    assert matrix.dtype == np.float32
    assert matrix[1, 0] == 1
    assert matrix[0, 1] == 0
    assert matrix[2, 1] == -0.75
    assert matrix[2, 0] == 0.25
    np.testing.assert_allclose(abs(matrix).sum(axis=1), 1)


def test_round_trip_preserves_large_neuron_ids_and_identity(small_graph, tmp_path):
    path = tmp_path / "graph.npz"
    save_graph(small_graph, path)
    restored = load_graph(path)
    assert restored.graph_id == small_graph.graph_id
    for key in ARRAY_NAMES:
        np.testing.assert_array_equal(getattr(restored, key), getattr(small_graph, key))
    assert restored.neuron_ids[0] == 2**60 + 7
    with pytest.raises(ValueError, match="read-only"):
        restored.neuron_ids[0] = 0


def test_changed_connection_changes_identity(small_graph):
    weights = small_graph.weights.copy()
    weights[0] = -weights[0]
    assert replace(small_graph, weights=weights).graph_id != small_graph.graph_id


@pytest.mark.parametrize("key,value", [("graph_id", "wrong"), ("directed_edges", 1)])
def test_manifest_tampering_is_rejected(small_graph, tmp_path, key, value):
    path = tmp_path / "graph.npz"
    save_graph(small_graph, path)
    manifest = json.loads(path.with_suffix(".json").read_text())
    manifest[key] = value
    path.with_suffix(".json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="does not match"):
        load_graph(path)


def test_array_tampering_is_rejected(small_graph, tmp_path):
    path = tmp_path / "graph.npz"
    save_graph(small_graph, path)
    arrays = {key: getattr(small_graph, key).copy() for key in ARRAY_NAMES}
    arrays["weights"][0] *= -1
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="does not match"):
        load_graph(path)


@pytest.mark.parametrize(
    "changes,message",
    [
        ({"pre": np.array([99, 1, 2, 3, 0])}, "endpoint"),
        ({"post": np.array([1, 2])}, "matching lengths"),
        ({"weights": np.ones(5, dtype=float)}, "integer array"),
        ({"neuron_ids": np.array([1, 1, 2, 3])}, "unique"),
        ({"weights": np.zeros(5, dtype=int)}, "nonzero"),
        ({"weights": np.array([50, 3, 4, 2, 1])}, "strength"),
    ],
)
def test_invalid_graphs_are_rejected(small_graph, changes, message):
    with pytest.raises(ValueError, match=message):
        replace(small_graph, **changes)


def test_bundled_graph_is_real_pinned_256_neuron_artifact():
    graph = load_graph()
    assert graph.node_count == 256
    assert len(graph.pre) == 7305
    assert graph.provenance["release"] == "FlyWire 783"
    assert graph.provenance["revision"] == "91bdd1e7dcf193f3e7ca5a8933497fcef63b7960"
    assert graph.graph_id == "09b0be15db188dd128ffb9a7bc755e9a9321b4660c7d7ecef83bebb43778f9df"
