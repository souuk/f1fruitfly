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
            inputs = torch.from_numpy(observation)
            action, rounds = self.controller.forward_with_activity(inputs)
            activity = rounds[-1]
            readout = self.controller.readout
            if self.controller.readout_hidden:
                # Exact, baseline-relative decomposition of the two pre-tanh logits.
                # Each hidden unit distributes its change along its incoming linear terms.
                first, _, last = readout
                drive = first.weight @ activity
                baseline_hidden = first.bias.tanh()
                delta = (first.bias + drive).tanh() - baseline_hidden
                safe_drive = torch.where(drive.abs() > 1e-6, drive, torch.ones_like(drive))
                slope = torch.where(
                    drive.abs() > 1e-6, delta / safe_drive, 1 - baseline_hidden.square()
                )
                weights = (last.weight * slope) @ first.weight
                baseline = last(baseline_hidden)
            else:
                weights, baseline = readout.weight, readout.bias
            contributions = (weights * activity).T
            adjacency = self.controller.effective_adjacency()
            post, pre = self.controller.edge_rows, self.controller.edge_columns
            messages = adjacency[post, pre] * rounds[-2, pre]
            sensory_drive = self.controller.encoder.weight * inputs
        return NeuralTelemetry(
            self.controller.graph_id,
            rounds[-1].numpy(),
            mode=self.mode,
            round_activity=rounds.numpy(),
            readout=action.numpy(),
            readout_contributions=contributions.numpy(),
            readout_baseline=baseline.detach().numpy(),
            sensory_drive=sensory_drive.numpy(),
            edge_messages=messages.numpy(),
        )
