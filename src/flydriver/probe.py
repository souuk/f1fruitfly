"""Opt-in observation of an untrained fly network, without controlling the car."""

import torch

from flydriver.controller import FlyController
from flydriver.graph import load_graph
from flydriver.telemetry import NeuralTelemetry


class NeuralProbe:
    def __init__(self):
        graph = load_graph()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            self.controller = FlyController(graph).eval()

    def observe(self, observation) -> NeuralTelemetry:
        with torch.inference_mode():
            action, rounds = self.controller.forward_with_activity(torch.from_numpy(observation))
        return NeuralTelemetry(
            self.controller.graph_id,
            rounds[-1].numpy(),
            mode="probe",
            round_activity=rounds.numpy(),
            readout=action.numpy(),
        )
