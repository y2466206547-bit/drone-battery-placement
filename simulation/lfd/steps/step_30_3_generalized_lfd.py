#!/usr/bin/env python3
"""Step-30.3 bounded behavior-cloning actor and ensemble inference helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


class BoundedLfdActor(nn.Module):
    """Two-layer actor with the frozen 22-D observation and 6-D action API."""

    def __init__(
        self,
        observation_mean: np.ndarray | torch.Tensor,
        observation_std: np.ndarray | torch.Tensor,
        action_low: np.ndarray | torch.Tensor,
        action_high: np.ndarray | torch.Tensor,
    ) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(22, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 6),
            nn.Tanh(),
        )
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

    def forward_normalized(self, observation: torch.Tensor) -> torch.Tensor:
        normalized_observation = (
            observation - self.observation_mean
        ) / self.observation_std
        return self.network(normalized_observation)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        normalized_action = self.forward_normalized(observation)
        return self.action_low + 0.5 * (normalized_action + 1.0) * (
            self.action_high - self.action_low
        )


def load_lfd_actor(path: str | Path, device: str | torch.device = "cpu") -> BoundedLfdActor:
    payload: dict[str, Any] = torch.load(
        Path(path), map_location=device, weights_only=True
    )
    actor = BoundedLfdActor(
        payload["observation_mean"],
        payload["observation_std"],
        payload["action_low"],
        payload["action_high"],
    ).to(device)
    actor.load_state_dict(payload["state_dict"], strict=True)
    actor.eval()
    return actor


class LfdEnsemble:
    """Mean-action inference plus normalized epistemic spread."""

    def __init__(self, actors: list[BoundedLfdActor]) -> None:
        if len(actors) != 5:
            raise ValueError("Step-30.3 ensemble requires exactly five actors")
        self.actors = actors

    @torch.no_grad()
    def predict(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        actions = torch.stack([actor(observation) for actor in self.actors], dim=0)
        normalized = torch.stack(
            [actor.forward_normalized(observation) for actor in self.actors], dim=0
        )
        return actions.mean(dim=0), normalized.std(dim=0, unbiased=False)


__all__ = ["BoundedLfdActor", "LfdEnsemble", "load_lfd_actor"]
