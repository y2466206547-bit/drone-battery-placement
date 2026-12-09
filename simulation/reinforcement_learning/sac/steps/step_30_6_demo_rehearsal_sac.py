#!/usr/bin/env python3
"""Demonstration-rehearsal SAC used to prevent LfD actor forgetting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from steps.step_30_5_safe_residual_sac import SacAgent
from steps.step_30_6_lfd_sac_initialization import load_lfd_mean_initializer


def rare_mask(observation: np.ndarray, action: np.ndarray) -> np.ndarray:
    return np.asarray(
        (observation[:, 15] > 0.5)
        | (observation[:, 11] > 0.5)
        | (np.abs(action[:, 3] - 1.0) > 1e-7)
        | (np.abs(action[:, 4]) > 1e-7)
        | (np.abs(action[:, 5] - 1.0) > 1e-7),
        dtype=bool,
    )


class DemoRehearsalSacAgent(SacAgent):
    """Standard SAC plus a bounded supervised actor-rehearsal update."""

    def configure_rehearsal(
        self,
        initializer_path: str | Path,
        demonstrations_path: str | Path,
        seed: int,
        every_sac_updates: int,
        rare_weight: float = 8.0,
    ) -> None:
        self.initializer_payload = load_lfd_mean_initializer(self.actor, initializer_path)
        self.initializer_path = str(initializer_path)
        self.rehearsal_every = int(every_sac_updates)
        if self.rehearsal_every <= 0:
            raise ValueError("rehearsal interval must be positive")
        data = np.load(Path(demonstrations_path))
        self.demo_observations = data["observations"].astype(np.float32)
        actions = data["actions"].astype(np.float32)
        low = self.action_low.detach().cpu().numpy()
        high = self.action_high.detach().cpu().numpy()
        self.demo_targets = (2.0 * (actions - low) / (high - low) - 1.0).astype(np.float32)
        self.demo_weights = np.where(
            rare_mask(self.demo_observations, actions), float(rare_weight), 1.0
        ).astype(np.float32)
        self.demo_rng = np.random.default_rng(int(seed) + 3060000)
        self.rehearsal_update_count = 0

    def update(self, replay) -> dict[str, float]:
        metrics = super().update(replay)
        rehearsal_loss = 0.0
        if self.update_count % self.rehearsal_every == 0:
            indices = self.demo_rng.integers(
                0, len(self.demo_observations), size=self.hyperparameters.batch_size
            )
            observation = torch.as_tensor(
                self.demo_observations[indices], dtype=torch.float32, device=self.device
            )
            target = torch.as_tensor(
                self.demo_targets[indices], dtype=torch.float32, device=self.device
            )
            weights = torch.as_tensor(
                self.demo_weights[indices], dtype=torch.float32, device=self.device
            )
            mean, _ = self.actor.distribution_parameters(observation)
            row_loss = torch.square(torch.tanh(mean) - target).mean(dim=1)
            loss = (row_loss * weights).sum() / weights.sum()
            self.actor_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.actor.parameters(), self.hyperparameters.gradient_norm_clip
            )
            self.actor_optimizer.step()
            rehearsal_loss = float(loss.detach().cpu().item())
            self.rehearsal_update_count += 1
        metrics["demo_rehearsal_loss"] = rehearsal_loss
        return metrics

    def checkpoint_payload(self, seed: int, environment_steps: int) -> dict[str, Any]:
        payload = super().checkpoint_payload(seed, environment_steps)
        payload["lfd_initialization"] = {
            "member_index": int(self.initializer_payload["member_index"]),
            "mean_pathway_only": True,
            "log_std_critic_temperature_pretrained": False,
        }
        payload["demo_rehearsal"] = {
            "every_sac_updates": self.rehearsal_every,
            "update_count": self.rehearsal_update_count,
            "critic_rehearsal": False,
        }
        return payload


__all__ = ["DemoRehearsalSacAgent", "rare_mask"]
