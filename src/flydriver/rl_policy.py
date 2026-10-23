"""SB3 PPO policy with an unchanged fly actor and an independent sensor-only critic."""

from __future__ import annotations

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from torch import nn

from flydriver.controller import FlyController
from flydriver.graph import load_graph
from flydriver.sensing import OBSERVATION_SIZE


class FlyActorCritic(ActorCriticPolicy):
    def __init__(
        self,
        observation_space,
        action_space,
        lr_schedule,
        *,
        graph_id=None,
        learn_edge_gains=False,
        readout_hidden=128,
        use_sde=False,
    ):
        if use_sde:
            raise ValueError("Fly PPO uses independent Gaussian exploration, not gSDE")
        graph = load_graph()
        if graph_id is not None and graph_id != graph.graph_id:
            raise ValueError("PPO actor requires the identified bundled fly graph")
        if observation_space.shape != (OBSERVATION_SIZE,) or action_space.shape != (2,):
            raise ValueError("PPO requires the 20-sensor and two-action contracts")
        self.fly_graph_id = graph.graph_id
        self.fly_edge_gains, self.fly_readout_hidden = learn_edge_gains, readout_hidden
        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            net_arch=[],
            ortho_init=False,
            normalize_images=False,
        )

    def _build(self, lr_schedule):
        self.actor = FlyController(
            load_graph(),
            learn_edge_gains=self.fly_edge_gains,
            readout_hidden=self.fly_readout_hidden,
        )
        self.value_net = nn.Sequential(
            nn.Linear(OBSERVATION_SIZE, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        # Standard SB3 Gaussian exploration; deterministic mean is exactly FlyController.
        self.log_std = nn.Parameter(torch.tensor(np.log([0.03, 0.1]), dtype=torch.float32))
        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )

    def get_distribution(self, obs):
        return self.action_dist.proba_distribution(self.actor(obs), self.log_std.clamp(-6, -0.5))

    def forward(self, obs, deterministic=False):
        distribution = self.get_distribution(obs)
        actions = distribution.get_actions(deterministic=deterministic)
        return actions, self.value_net(obs), distribution.log_prob(actions)

    def evaluate_actions(self, obs, actions):
        distribution = self.get_distribution(obs)
        return self.value_net(obs), distribution.log_prob(actions), distribution.entropy()

    def predict_values(self, obs):
        return self.value_net(obs)

    def _predict(self, observation, deterministic=False):
        return self.get_distribution(observation).get_actions(deterministic=deterministic)

    def _get_constructor_parameters(self):
        return {
            "observation_space": self.observation_space,
            "action_space": self.action_space,
            "lr_schedule": self._dummy_schedule,
            "graph_id": self.fly_graph_id,
            "learn_edge_gains": self.fly_edge_gains,
            "readout_hidden": self.fly_readout_hidden,
        }


class FlyPPO(PPO):
    training_threads = 1
    anchor_weight = 0.0
    anchor_observations = None
    anchor_actions = None

    def train(self):
        if not self.anchor_weight:
            return super().train()
        observations = torch.as_tensor(self.anchor_observations, dtype=torch.float32)
        actions = torch.as_tensor(self.anchor_actions, dtype=torch.float32)
        scale = torch.tensor([0.03, 0.1])
        losses = []

        def add_anchor_gradient(optimizer, args, kwargs):
            # Keep PPO's library implementation. Add a fixed-reference auxiliary gradient
            # immediately before each real Adam step, then reapply its gradient limit.
            indices = torch.randint(len(observations), (64,))
            with torch.enable_grad():
                predicted = self.policy.actor(observations[indices])
                loss = 0.5 * ((predicted - actions[indices]) / scale).square().sum(dim=-1).mean()
                (self.anchor_weight * loss).backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            losses.append(float(loss.detach()))

        hook = self.policy.optimizer.register_step_pre_hook(add_anchor_gradient)
        try:
            result = super().train()
            self.logger.record("train/reference_action_kl", float(np.mean(losses)))
            return result
        finally:
            hook.remove()

    def collect_rollouts(self, *args, **kwargs):
        torch.set_num_threads(1)
        try:
            return super().collect_rollouts(*args, **kwargs)
        finally:
            torch.set_num_threads(self.training_threads)
