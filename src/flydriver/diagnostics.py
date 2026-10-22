"""Checkpoint-1 acceptance checks and CPU-only controller microbenchmarks."""

from __future__ import annotations

import copy
import platform
import statistics
from time import perf_counter

import torch

from flydriver.controller import ACTION_SIZE, OBSERVATION_SIZE, PROPAGATION_STEPS, FlyController
from flydriver.graph import FlyGraph


def check_controller(graph: FlyGraph, *, seed: int = 7, threads: int = 1) -> dict:
    if threads < 1:
        raise ValueError("Thread count must be positive")
    torch.set_num_threads(threads)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = FlyController(graph)
        inputs = torch.rand(128, OBSERVATION_SIZE) * 2 - 1
        targets = torch.stack((inputs[:, 0], inputs[:, 1]), dim=-1) * 0.5
        original_graph = model.adjacency.detach().clone()
        with torch.no_grad():
            before = model(inputs)
            repeated = model(inputs)
            initial_loss = nn_mse(before, targets).item()
            ablated = copy.deepcopy(model)
            ablated.adjacency.zero_()
            ablation_difference = (before - ablated(inputs)).abs().max().item()
        loss = nn_mse(model(inputs), targets)
        loss.backward()
        gradients = {
            name: parameter.grad.norm().item()
            for name, parameter in model.named_parameters()
            if parameter.grad is not None
        }
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        for _ in range(100):
            optimizer.zero_grad(set_to_none=True)
            nn_mse(model(inputs), targets).backward()
            optimizer.step()
        with torch.no_grad():
            final_loss = nn_mse(model(inputs), targets).item()
        checks = {
            "finite_actions": bool(torch.isfinite(before).all()),
            "bounded_actions": bool((before.abs() <= 1).all()),
            "correct_action_shape": list(before.shape) == [128, ACTION_SIZE],
            "stateless_repeatable_actions": bool(torch.equal(before, repeated)),
            "encoder_receives_gradients": gradients.get("encoder.weight", 0) > 0,
            "readout_receives_gradients": gradients.get("readout.weight", 0) > 0,
            "all_gradients_finite": all(
                parameter.grad is not None and bool(torch.isfinite(parameter.grad).all())
                for parameter in model.parameters()
            ),
            "connectivity_changes_actions": ablation_difference > 1e-7,
            "graph_remains_fixed_during_learning": bool(
                torch.equal(original_graph, model.adjacency)
            ),
            "synthetic_task_loss_decreases": final_loss < initial_loss * 0.8,
        }
        return {
            "passed": all(checks.values()),
            "checks": checks,
            "seed": seed,
            "synthetic_fit": {
                "samples": 128,
                "optimizer_steps": 100,
                "initial_mse": initial_loss,
                "final_mse": final_loss,
                "interpretation": "Engineering gradient check; not evidence of driving ability.",
            },
            "gradient_norms": gradients,
            "connectivity_ablation_max_action_difference": ablation_difference,
        }


def nn_mse(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.mse_loss(prediction, target)


def benchmark_controller(
    graph: FlyGraph, *, iterations: int = 200, seed: int = 7, threads: int = 1
) -> dict:
    if iterations < 1 or threads < 1:
        raise ValueError("Iteration and thread counts must be positive")
    torch.set_num_threads(threads)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = FlyController(graph)
        timings = {}
        for batch in (1, 64):
            inputs = torch.rand(batch, OBSERVATION_SIZE) * 2 - 1
            with torch.inference_mode():
                for _ in range(20):
                    model(inputs)
                samples = []
                for _ in range(iterations):
                    start = perf_counter()
                    model(inputs)
                    samples.append(perf_counter() - start)
            median = statistics.median(samples)
            timings[f"batch_{batch}"] = {
                "median_latency_ms": median * 1000,
                "median_observations_per_second": batch / median,
                "observations_per_second_overall": batch * iterations / sum(samples),
            }
        inputs = torch.rand(64, OBSERVATION_SIZE) * 2 - 1
        targets = torch.zeros(64, ACTION_SIZE)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        start = perf_counter()
        for _ in range(iterations):
            optimizer.zero_grad(set_to_none=True)
            nn_mse(model(inputs), targets).backward()
            optimizer.step()
        elapsed = perf_counter() - start
        return {
            "graph": graph.summary(),
            "environment": {
                "python": platform.python_version(),
                "pytorch": torch.__version__,
                "platform": platform.platform(),
                "processor": platform.processor(),
                "device": "cpu",
                "torch_threads": torch.get_num_threads(),
            },
            "model": {
                "observation_size": OBSERVATION_SIZE,
                "action_size": ACTION_SIZE,
                "propagation_steps": PROPAGATION_STEPS,
                "trainable_parameters": sum(p.numel() for p in model.parameters()),
                "fixed_adjacency_elements": model.adjacency.numel(),
            },
            "iterations": iterations,
            "inference": timings,
            "synthetic_optimizer_updates_per_second": iterations / elapsed,
            "limitations": (
                "Controller-only CPU microbenchmark. Excludes physics, sensing, rendering, "
                "PPO rollout collection and PPO updates. Does not predict total training time."
            ),
        }
