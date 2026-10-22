import numpy as np
import pytest

from flydriver.graph import FlyGraph


@pytest.fixture
def small_graph():
    return FlyGraph(
        neuron_ids=np.array([2**60 + 7, 2**60 + 3, 2**60 + 9, 2**60 + 1]),
        source_indices=np.array([10, 11, 12, 13]),
        pre=np.array([0, 1, 2, 3, 0]),
        post=np.array([1, 2, 3, 0, 2]),
        weights=np.array([5, -3, 4, 2, 1]),
        synapse_counts=np.array([5, 3, 4, 2, 1]),
        provenance={"fixture": True, "extraction": {"algorithm": "unit-test"}},
    )
