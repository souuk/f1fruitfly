"""Capture actual neural telemetry for an untrained probe or a loaded driving policy."""

import torch

from flydriver.controller import FlyController
from flydriver.graph import load_graph
from flydriver.telemetry import NeuralTelemetry


class NeuralProbe:
    def __init__(self, controller: FlyController | None = None):
        self.mode = "policy" if controller is not None else "probe"
        if controller is not None:
            self.controller = controller.eval()
            return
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
            mode=self.mode,
            round_activity=rounds.numpy(),
            readout=action.numpy(),
        )
