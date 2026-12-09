#!/usr/bin/env python3
"""Safety-supervised deterministic inference for a frozen SAC actor."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from steps.step_30_2_local_insertion_env import (
    LocalBatteryInsertionEnv,
    analytic_expert_action,
)
from steps.step_30_5_safe_residual_sac import SquashedGaussianActor


@dataclass(frozen=True)
class SacDecision:
    action: np.ndarray
    learned_authority: bool
    fallback_reason: str | None
    maximum_absolute_observation_z: float


class SafetySupervisedSacPolicy:
    """Keep sensor/OOD gates outside the learned actor and before contact."""

    def __init__(
        self,
        actor: SquashedGaussianActor,
        observation_z_threshold: float = 12.0,
        device: str | torch.device = "cpu",
    ) -> None:
        self.actor = actor.to(device).eval()
        self.device = torch.device(device)
        self.observation_z_threshold = float(observation_z_threshold)

    @torch.no_grad()
    def decide(self, observation: np.ndarray) -> SacDecision:
        acceptable, reason = LocalBatteryInsertionEnv.observation_is_acceptable(
            observation
        )
        if not acceptable:
            return SacDecision(
                action=np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32),
                learned_authority=False,
                fallback_reason=reason,
                maximum_absolute_observation_z=float("inf"),
            )
        mean = self.actor.observation_mean.detach().cpu().numpy()
        std = self.actor.observation_std.detach().cpu().numpy()
        maximum_z = float(np.max(np.abs((observation - mean) / std)))
        if not np.isfinite(maximum_z) or maximum_z > self.observation_z_threshold:
            return SacDecision(
                action=analytic_expert_action(observation),
                learned_authority=False,
                fallback_reason="observation_distribution_ood",
                maximum_absolute_observation_z=maximum_z,
            )
        tensor = torch.as_tensor(
            observation, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        action = self.actor.deterministic(tensor).squeeze(0).cpu().numpy()
        if not np.isfinite(action).all():
            return SacDecision(
                action=analytic_expert_action(observation),
                learned_authority=False,
                fallback_reason="nonfinite_policy_action",
                maximum_absolute_observation_z=maximum_z,
            )
        return SacDecision(
            action=action.astype(np.float32),
            learned_authority=True,
            fallback_reason=None,
            maximum_absolute_observation_z=maximum_z,
        )


__all__ = ["SacDecision", "SafetySupervisedSacPolicy"]
