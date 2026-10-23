"""Measure sensor sensitivity through the saved fly; never modify its weights."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from flydriver.best_policy import BestPolicyStore
from flydriver.controller import PROPAGATION_STEPS
from flydriver.graph import load_graph
from flydriver.learning import load_demonstrations, load_driving_controller, write_report
from flydriver.track import SHANGHAI_TRACK_ID, Track


@torch.inference_mode()
def sensor_jacobians(actor, observations):
    """Exact local derivatives, including the encoder and all three graph rounds."""
    x = torch.as_tensor(observations, dtype=torch.float32)
    activity = actor.encoder(x).tanh()
    jacobian = (1 - activity.square())[:, :, None] * actor.encoder.weight[None]
    adjacency = actor.effective_adjacency()
    layers = []
    for round_index in range(PROPAGATION_STEPS + 1):
        if round_index:
            activity = torch.nn.functional.linear(activity, adjacency).tanh()
            jacobian = (1 - activity.square())[:, :, None] * (adjacency @ jacobian)
        layers.append((activity, jacobian))
    return layers


@torch.inference_mode()
def encoding_metrics(actor, observations):
    layers = []
    for index, (activity, jacobian) in enumerate(sensor_jacobians(actor, observations)):
        values = torch.linalg.svdvals(jacobian.double())
        layers.append(
            {
                "name": f"round_{index}" if index else "encoder",
                "fraction_abs_activity_above_0_99": float((abs(activity) > 0.99).float().mean()),
                "median_sensor_jacobian_singular_values": values.median(dim=0).values.tolist(),
                "median_numerical_rank_relative_1e_4": float(
                    (values > values[:, :1] * 1e-4).sum(dim=1).float().median()
                ),
            }
        )
    return {"samples": len(observations), "layers": layers}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=512)
    args = parser.parse_args()
    if args.samples < 2:
        raise ValueError("At least two observations are required")
    torch.set_num_threads(1)
    graph = load_graph()
    store = BestPolicyStore(graph)
    actor = load_driving_controller(store.checkpoint, graph, Track.shanghai())
    observations, _, _, _ = load_demonstrations(
        Path("data/demonstrations/visible-recovery.npz"), graph
    )
    rng = np.random.default_rng(20261031)
    sample = observations[
        rng.choice(len(observations), min(args.samples, len(observations)), replace=False)
    ]
    with np.load("data/demonstrations/targeted-recovery-5856.npz", allow_pickle=False) as data:
        correction = data["observations"]
        correction = correction[
            rng.choice(len(correction), min(args.samples, len(correction)), replace=False)
        ]
    write_report(
        args.output,
        {
            "track_id": SHANGHAI_TRACK_ID,
            "graph_id": graph.graph_id,
            "checkpoint_sha256": hashlib.sha256(store.checkpoint.read_bytes()).hexdigest(),
            "method": "analytic_sensor_to_activity_jacobian",
            "visible_recovery": encoding_metrics(actor, sample),
            "targeted_corrections": encoding_metrics(actor, correction),
        },
    )
    print(args.output)


if __name__ == "__main__":
    main()
