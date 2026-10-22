"""Deterministic strongest-edge extraction from pinned, verified public source data."""

from __future__ import annotations

import heapq
from pathlib import Path

import numpy as np

from flydriver.graph import FlyGraph, save_graph
from flydriver.sources import SOURCE_RELEASE, SOURCE_REPOSITORY, SOURCE_REVISION, fetch_sources

EXTRACTION_ALGORITHM = "strongest-frontier-edge-v1"


def select_neurons(
    neuron_ids: np.ndarray, pre: np.ndarray, post: np.ndarray, weights: np.ndarray, count: int
) -> np.ndarray:
    """Expand the strongest incident edge, breaking ties with exact FlyWire IDs.

    Both directions are used only for selecting a weakly connected population.
    The resulting graph keeps the original directed edges and signed weights.
    Memory is O(V + E), without constructing millions of Python edge objects.
    """
    if count < 2 or count > len(neuron_ids):
        raise ValueError(f"Neuron count must be between 2 and {len(neuron_ids)}")
    magnitude = np.abs(weights)
    n = len(neuron_ids)
    degree = np.bincount(pre, weights=magnitude, minlength=n)
    degree += np.bincount(post, weights=magnitude, minlength=n)
    candidates = np.flatnonzero(degree == degree.max())
    root = int(candidates[np.argmin(neuron_ids[candidates])])

    orders = (np.argsort(pre, kind="stable"), np.argsort(post, kind="stable"))
    offsets = tuple(
        np.concatenate(([0], np.cumsum(np.bincount(endpoint, minlength=n))))
        for endpoint in (pre, post)
    )
    chosen = np.zeros(n, dtype=bool)
    best = np.zeros(n, dtype=np.int64)
    frontier: list[tuple[int, int, int]] = []
    selected = []

    def visit(node: int) -> None:
        chosen[node] = True
        selected.append(node)
        for direction, neighbor_array in enumerate((post, pre)):
            edge_indices = orders[direction][
                offsets[direction][node] : offsets[direction][node + 1]
            ]
            for edge in edge_indices:
                neighbor = int(neighbor_array[edge])
                strength = int(magnitude[edge])
                if not chosen[neighbor] and strength > best[neighbor]:
                    best[neighbor] = strength
                    heapq.heappush(frontier, (-strength, int(neuron_ids[neighbor]), neighbor))

    visit(root)
    while len(selected) < count:
        while frontier:
            negative_strength, _, node = heapq.heappop(frontier)
            if not chosen[node] and -negative_strength == best[node]:
                visit(node)
                break
        else:
            raise ValueError(
                f"Root's nonzero connected component has only {len(selected)} neurons; "
                "request a smaller graph"
            )
    return np.asarray(selected, dtype=np.int64)


def prepare_data(
    output: Path, cache_dir: Path, *, count: int = 256, offline: bool = False
) -> FlyGraph:
    try:
        import pandas as pd
    except ImportError as error:
        raise RuntimeError(
            "Data preparation requires the 'data' extra: pip install '.[data]'"
        ) from error

    paths, source_records = fetch_sources(cache_dir, offline=offline)
    complete = pd.read_csv(paths["Completeness_783.csv"], index_col=0)
    neuron_ids = complete.index.to_numpy(dtype=np.int64)
    columns = [
        "Presynaptic_Index",
        "Postsynaptic_Index",
        "Connectivity",
        "Excitatory x Connectivity",
    ]
    edges = pd.read_parquet(paths["Connectivity_783.parquet"], columns=columns)
    pre = edges["Presynaptic_Index"].to_numpy()
    post = edges["Postsynaptic_Index"].to_numpy()
    weights = edges["Excitatory x Connectivity"].to_numpy()
    if min(pre.min(), post.min()) < 0 or max(pre.max(), post.max()) >= len(neuron_ids):
        raise ValueError("Upstream edge indices do not match the neuron table")
    selected = select_neurons(neuron_ids, pre, post, weights, count)
    local = np.full(len(neuron_ids), -1, dtype=np.int64)
    local[selected] = np.arange(count)
    keep = (local[pre] >= 0) & (local[post] >= 0)
    selected_pre, selected_post = local[pre[keep]], local[post[keep]]
    selected_weights = weights[keep]
    counts = edges["Connectivity"].to_numpy()[keep]
    order = np.lexsort((counts, selected_weights, selected_post, selected_pre))
    graph = FlyGraph(
        neuron_ids=neuron_ids[selected],
        source_indices=selected,
        pre=selected_pre[order],
        post=selected_post[order],
        weights=selected_weights[order],
        synapse_counts=counts[order],
        provenance={
            "repository": SOURCE_REPOSITORY,
            "revision": SOURCE_REVISION,
            "release": SOURCE_RELEASE,
            "sources": source_records,
            "extraction": {
                "algorithm": EXTRACTION_ALGORITHM,
                "neuron_count": count,
                "root": "maximum total absolute incoming plus outgoing weight",
                "root_neuron_id": str(neuron_ids[selected[0]]),
                "ties": "smallest exact FlyWire neuron ID",
                "selection_direction": "incident edges in either direction",
                "retained_edges": "all original directed edges within the selected population",
                "signed_weight_column": "Excitatory x Connectivity",
                "normalization": "sum of absolute incoming weights; applied at runtime",
            },
        },
    )
    save_graph(graph, output)
    return graph
