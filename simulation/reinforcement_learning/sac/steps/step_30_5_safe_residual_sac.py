#!/usr/bin/env python3
"""Project-local Soft Actor-Critic backend for Step-30.5/30.6.

The actor consumes the frozen 22-D sensor-derived observation and emits the
same bounded six-dimensional local insertion action as Step-30.3.  The
environment's traditional shield remains the final control authority.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0


class SquashedGaussianActor(nn.Module):
    """Two-layer 256-unit SAC actor with bounded physical actions."""

    def __init__(
        self,
        observation_mean: np.ndarray | torch.Tensor,
        observation_std: np.ndarray | torch.Tensor,
        action_low: np.ndarray | torch.Tensor,
        action_high: np.ndarray | torch.Tensor,
    ) -> None:
        super().__init__()
        self.hidden_1 = nn.Linear(22, 256)
        self.hidden_2 = nn.Linear(256, 256)
        self.mean_head = nn.Linear(256, 6)
        self.log_std_head = nn.Linear(256, 6)
        nn.init.uniform_(self.mean_head.weight, -3e-3, 3e-3)
        nn.init.uniform_(self.mean_head.bias, -3e-3, 3e-3)
        nn.init.uniform_(self.log_std_head.weight, -3e-3, 3e-3)
        nn.init.uniform_(self.log_std_head.bias, -3e-3, 3e-3)
        self.register_buffer(
            "observation_mean", torch.as_tensor(observation_mean, dtype=torch.float32)
        )
        self.register_buffer(
            "observation_std", torch.as_tensor(observation_std, dtype=torch.float32)
        )
        self.register_buffer(
            "action_low", torch.as_tensor(action_low, dtype=torch.float32)
        )
        self.register_buffer(
            "action_high", torch.as_tensor(action_high, dtype=torch.float32)
        )

    def normalize_observation(self, observation: torch.Tensor) -> torch.Tensor:
        return (observation - self.observation_mean) / self.observation_std

    def distribution_parameters(
        self, observation: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = F.relu(self.hidden_1(self.normalize_observation(observation)))
        hidden = F.relu(self.hidden_2(hidden))
        mean = self.mean_head(hidden)
        log_std = torch.clamp(self.log_std_head(hidden), LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

    def scale_action(self, normalized_action: torch.Tensor) -> torch.Tensor:
        return self.action_low + 0.5 * (normalized_action + 1.0) * (
            self.action_high - self.action_low
        )

    def sample(
        self, observation: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std = self.distribution_parameters(observation)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        pre_tanh = normal.rsample()
        normalized_action = torch.tanh(pre_tanh)
        log_probability = normal.log_prob(pre_tanh) - torch.log(
            1.0 - normalized_action.pow(2) + 1e-6
        )
        log_probability = log_probability.sum(dim=-1, keepdim=True)
        return self.scale_action(normalized_action), normalized_action, log_probability

    def deterministic(self, observation: torch.Tensor) -> torch.Tensor:
        mean, _ = self.distribution_parameters(observation)
        return self.scale_action(torch.tanh(mean))


class TwinQNetwork(nn.Module):
    """One Q network; two independent instances are used by SAC."""

    def __init__(
        self,
        observation_mean: np.ndarray | torch.Tensor,
        observation_std: np.ndarray | torch.Tensor,
    ) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(28, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )
        self.register_buffer(
            "observation_mean", torch.as_tensor(observation_mean, dtype=torch.float32)
        )
        self.register_buffer(
            "observation_std", torch.as_tensor(observation_std, dtype=torch.float32)
        )

    def forward(
        self, observation: torch.Tensor, normalized_action: torch.Tensor
    ) -> torch.Tensor:
        normalized_observation = (
            observation - self.observation_mean
        ) / self.observation_std
        return self.network(torch.cat([normalized_observation, normalized_action], dim=-1))


class ReplayBuffer:
    """Fixed-capacity NumPy replay with deterministic generator sampling."""

    def __init__(self, capacity: int, seed: int) -> None:
        self.capacity = int(capacity)
        if self.capacity <= 0:
            raise ValueError("capacity must be positive")
        self.observations = np.empty((self.capacity, 22), dtype=np.float32)
        self.actions = np.empty((self.capacity, 6), dtype=np.float32)
        self.rewards = np.empty((self.capacity, 1), dtype=np.float32)
        self.next_observations = np.empty((self.capacity, 22), dtype=np.float32)
        self.dones = np.empty((self.capacity, 1), dtype=np.float32)
        self.position = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def add(
        self,
        observation: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_observation: np.ndarray,
        done: bool,
    ) -> None:
        index = self.position
        self.observations[index] = observation
        self.actions[index] = action
        self.rewards[index, 0] = reward
        self.next_observations[index] = next_observation
        self.dones[index, 0] = float(done)
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self, batch_size: int, device: torch.device
    ) -> tuple[torch.Tensor, ...]:
        if self.size < batch_size:
            raise ValueError("not enough replay rows")
        indices = self.rng.integers(0, self.size, size=int(batch_size))
        arrays = (
            self.observations[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_observations[indices],
            self.dones[indices],
        )
        return tuple(torch.as_tensor(value, device=device) for value in arrays)


@dataclass(frozen=True)
class SacHyperparameters:
    discount: float = 0.99
    tau: float = 0.005
    learning_rate: float = 3e-4
    batch_size: int = 256
    target_entropy: float = -6.0
    gradient_norm_clip: float = 10.0


class SacAgent:
    """Twin-critic SAC with automatic entropy-temperature tuning."""

    def __init__(
        self,
        observation_mean: np.ndarray,
        observation_std: np.ndarray,
        action_low: np.ndarray,
        action_high: np.ndarray,
        hyperparameters: SacHyperparameters,
        device: torch.device,
    ) -> None:
        self.device = device
        self.hyperparameters = hyperparameters
        self.actor = SquashedGaussianActor(
            observation_mean, observation_std, action_low, action_high
        ).to(device)
        self.critic_1 = TwinQNetwork(observation_mean, observation_std).to(device)
        self.critic_2 = TwinQNetwork(observation_mean, observation_std).to(device)
        self.target_critic_1 = TwinQNetwork(observation_mean, observation_std).to(device)
        self.target_critic_2 = TwinQNetwork(observation_mean, observation_std).to(device)
        self.target_critic_1.load_state_dict(self.critic_1.state_dict())
        self.target_critic_2.load_state_dict(self.critic_2.state_dict())
        self.target_critic_1.requires_grad_(False)
        self.target_critic_2.requires_grad_(False)
        learning_rate = hyperparameters.learning_rate
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=learning_rate)
        self.critic_optimizer = torch.optim.Adam(
            [*self.critic_1.parameters(), *self.critic_2.parameters()],
            lr=learning_rate,
        )
        self.log_alpha = torch.tensor(
            0.0, dtype=torch.float32, device=device, requires_grad=True
        )
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=learning_rate)
        self.action_low = torch.as_tensor(action_low, dtype=torch.float32, device=device)
        self.action_high = torch.as_tensor(action_high, dtype=torch.float32, device=device)
        self.update_count = 0

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def normalize_action(self, action: torch.Tensor) -> torch.Tensor:
        return 2.0 * (action - self.action_low) / (
            self.action_high - self.action_low
        ) - 1.0

    @torch.no_grad()
    def act(self, observation: np.ndarray, deterministic: bool) -> np.ndarray:
        tensor = torch.as_tensor(
            observation, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        if deterministic:
            action = self.actor.deterministic(tensor)
        else:
            action, _, _ = self.actor.sample(tensor)
        return action.squeeze(0).cpu().numpy().astype(np.float32)

    def update(self, replay: ReplayBuffer) -> dict[str, float]:
        hp = self.hyperparameters
        observation, action, reward, next_observation, done = replay.sample(
            hp.batch_size, self.device
        )
        normalized_action = self.normalize_action(action)
        with torch.no_grad():
            _, next_normalized_action, next_log_probability = self.actor.sample(
                next_observation
            )
            next_q = torch.minimum(
                self.target_critic_1(next_observation, next_normalized_action),
                self.target_critic_2(next_observation, next_normalized_action),
            ) - self.alpha.detach() * next_log_probability
            target_q = reward + hp.discount * (1.0 - done) * next_q

        q_1 = self.critic_1(observation, normalized_action)
        q_2 = self.critic_2(observation, normalized_action)
        critic_loss = F.mse_loss(q_1, target_q) + F.mse_loss(q_2, target_q)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(
            [*self.critic_1.parameters(), *self.critic_2.parameters()],
            hp.gradient_norm_clip,
        )
        self.critic_optimizer.step()

        _, policy_normalized_action, log_probability = self.actor.sample(observation)
        policy_q = torch.minimum(
            self.critic_1(observation, policy_normalized_action),
            self.critic_2(observation, policy_normalized_action),
        )
        actor_loss = (self.alpha.detach() * log_probability - policy_q).mean()
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), hp.gradient_norm_clip)
        self.actor_optimizer.step()

        alpha_loss = -(
            self.log_alpha * (log_probability.detach() + hp.target_entropy)
        ).mean()
        self.alpha_optimizer.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_optimizer.step()

        with torch.no_grad():
            for target, source in (
                (self.target_critic_1, self.critic_1),
                (self.target_critic_2, self.critic_2),
            ):
                for target_parameter, parameter in zip(
                    target.parameters(), source.parameters()
                ):
                    target_parameter.mul_(1.0 - hp.tau).add_(parameter, alpha=hp.tau)
        self.update_count += 1
        return {
            "critic_loss": float(critic_loss.detach().cpu().item()),
            "actor_loss": float(actor_loss.detach().cpu().item()),
            "alpha_loss": float(alpha_loss.detach().cpu().item()),
            "alpha": float(self.alpha.detach().cpu().item()),
            "mean_target_q": float(target_q.detach().mean().cpu().item()),
        }

    def checkpoint_payload(self, seed: int, environment_steps: int) -> dict[str, Any]:
        return {
            "schema": "step_30_5_sac_checkpoint_v1",
            "seed": int(seed),
            "environment_steps": int(environment_steps),
            "update_count": int(self.update_count),
            "hyperparameters": self.hyperparameters.__dict__,
            "actor_state_dict": {
                key: value.detach().cpu().clone() for key, value in self.actor.state_dict().items()
            },
            "critic_1_state_dict": {
                key: value.detach().cpu().clone() for key, value in self.critic_1.state_dict().items()
            },
            "critic_2_state_dict": {
                key: value.detach().cpu().clone() for key, value in self.critic_2.state_dict().items()
            },
            "target_critic_1_state_dict": {
                key: value.detach().cpu().clone() for key, value in self.target_critic_1.state_dict().items()
            },
            "target_critic_2_state_dict": {
                key: value.detach().cpu().clone() for key, value in self.target_critic_2.state_dict().items()
            },
            "log_alpha": self.log_alpha.detach().cpu().clone(),
        }


def load_sac_actor(
    path: str | Path, device: str | torch.device = "cpu"
) -> tuple[SquashedGaussianActor, dict[str, Any]]:
    payload: dict[str, Any] = torch.load(
        Path(path), map_location=device, weights_only=True
    )
    state = payload["actor_state_dict"]
    actor = SquashedGaussianActor(
        state["observation_mean"],
        state["observation_std"],
        state["action_low"],
        state["action_high"],
    ).to(device)
    actor.load_state_dict(state, strict=True)
    actor.eval()
    return actor, payload


__all__ = [
    "ReplayBuffer",
    "SacAgent",
    "SacHyperparameters",
    "SquashedGaussianActor",
    "TwinQNetwork",
    "load_sac_actor",
]
