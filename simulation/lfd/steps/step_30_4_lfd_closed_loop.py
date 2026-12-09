#!/usr/bin/env python3
"""Safety-supervised Step-30.4 LfD ensemble closed-loop policy."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from steps.step_30_2_local_insertion_env import (
    LocalBatteryInsertionEnv,
    analytic_expert_action,
)
from steps.step_30_3_generalized_lfd import load_lfd_actor


@dataclass(frozen=True)
class LfdDecision:
    action: np.ndarray
    learned_authority: bool
    fallback_reason: str | None
    maximum_normalized_ensemble_std: float
    maximum_absolute_observation_z: float


class SafetySupervisedLfdPolicy:
    """Mean-action LfD ensemble with deterministic analytic fallback."""

    def __init__(
        self,
        model_paths: list[str | Path],
        uncertainty_threshold: float,
        observation_z_threshold: float,
        device: str | torch.device = "cpu",
    ) -> None:
        if len(model_paths) != 5:
            raise ValueError("Exactly five Step-30.3 models are required")
        self.device = torch.device(device)
        self.actors = [load_lfd_actor(path, self.device) for path in model_paths]
        self.uncertainty_threshold = float(uncertainty_threshold)
        self.observation_z_threshold = float(observation_z_threshold)
        if self.uncertainty_threshold <= 0.0 or self.observation_z_threshold <= 0.0:
            raise ValueError("Safety thresholds must be positive")

    @torch.no_grad()
    def decide(self, observation: np.ndarray) -> LfdDecision:
        observation_array = np.asarray(observation, dtype=np.float32)
        acceptable, sensor_reason = LocalBatteryInsertionEnv.observation_is_acceptable(
            observation_array
        )
        if not acceptable:
            return LfdDecision(
                action=analytic_expert_action(observation_array),
                learned_authority=False,
                fallback_reason=sensor_reason,
                maximum_normalized_ensemble_std=float("inf"),
                maximum_absolute_observation_z=float("inf"),
            )
        tensor = torch.as_tensor(
            observation_array, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        normalized_actions = torch.stack(
            [actor.forward_normalized(tensor) for actor in self.actors], dim=0
        )
        physical_actions = torch.stack(
            [actor(tensor) for actor in self.actors], dim=0
        )
        maximum_std = float(
            normalized_actions.std(dim=0, unbiased=False).max().item()
        )
        actor = self.actors[0]
        maximum_z = float(
            torch.abs(
                (tensor - actor.observation_mean) / actor.observation_std
            ).max().item()
        )
        fallback_reason: str | None = None
        if not torch.isfinite(physical_actions).all():
            fallback_reason = "nonfinite_lfd_output"
        elif maximum_z > self.observation_z_threshold:
            fallback_reason = "observation_ood"
        elif maximum_std > self.uncertainty_threshold:
            fallback_reason = "ensemble_uncertainty"
        if fallback_reason is not None:
            return LfdDecision(
                action=analytic_expert_action(observation_array),
                learned_authority=False,
                fallback_reason=fallback_reason,
                maximum_normalized_ensemble_std=maximum_std,
                maximum_absolute_observation_z=maximum_z,
            )
        return LfdDecision(
            action=physical_actions.mean(dim=0).squeeze(0).cpu().numpy(),
            learned_authority=True,
            fallback_reason=None,
            maximum_normalized_ensemble_std=maximum_std,
            maximum_absolute_observation_z=maximum_z,
        )


__all__ = ["LfdDecision", "SafetySupervisedLfdPolicy"]
