"""Capture real bundled-policy telemetry at the supported native dashboard sizes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pygame
import torch

from flydriver.controller import FlyController
from flydriver.environment import DrivingEnv
from flydriver.graph import load_graph
from flydriver.learning import track_id
from flydriver.probe import NeuralProbe
from flydriver.viewer import RaceView


def capture(directory):
    directory.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    graph = load_graph()
    controller = FlyController.load(Path("src/flydriver/assets/imitation.pt"), graph)
    probe = NeuralProbe(controller)
    env = DrivingEnv()
    observation, _ = env.reset(seed=7)
    sample = probe.observe(observation)
    views = [RaceView(*size, headless=True) for size in ((1440, 900), (1024, 720), (1000, 700))]
    try:
        for _ in range(300):
            if env.done:
                break
            observation, *_ = env.step(sample.readout)
            sample = probe.observe(observation)
            for view in views:
                view.draw(env, neural=sample)
        for name, view in zip(("desktop", "compact", "minimum"), views, strict=True):
            pygame.image.save(view.surface, directory / f"{name}.png")
        primary = views[0]
        primary.brain.selected = int(np.argmax(np.abs(sample.readout_contributions[:, 0])))
        primary.draw(env, neural=sample)
        pygame.image.save(primary.surface, directory / "inspected.png")
        while not env.done:
            observation, *_ = env.step(sample.readout)
            sample = probe.observe(observation)
        primary.draw(env, neural=sample)
        pygame.image.save(primary.surface, directory / "terminal.png")
        env.reset()
        primary.draw(env)
        pygame.image.save(primary.surface, directory / "manual.png")
        result = {
            "track_id": track_id(env.track),
            "graph_id": graph.graph_id,
            "checkpoint": "src/flydriver/assets/imitation.pt",
            "states": [
                "policy at 300 decisions",
                "selected neuron",
                "actual failed attempt",
                "manual",
            ],
            "sizes": [[view.width, view.height] for view in views],
        }
        (directory / "capture.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))
    finally:
        for view in views:
            view.close()
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".impeccable/review"))
    capture(parser.parse_args().output)
