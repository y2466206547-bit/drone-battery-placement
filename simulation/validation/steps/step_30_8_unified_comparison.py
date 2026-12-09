#!/usr/bin/env python3
"""Uniform four-arm Tier-A evaluation interface for Step 30.8."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from steps.step_30_2_local_insertion_env import (
    LocalBatteryInsertionEnv,
    analytic_expert_action,
)
from steps.step_30_4_lfd_closed_loop import SafetySupervisedLfdPolicy
from steps.step_30_5_sac_closed_loop import SafetySupervisedSacPolicy


@dataclass(frozen=True)
class UnifiedDecision:
    action: np.ndarray
    learned_authority: bool
    fallback_reason: str | None
    maximum_absolute_observation_z: float
    maximum_normalized_ensemble_std: float


class UnifiedPolicy(Protocol):
    def decide(self, observation: np.ndarray) -> UnifiedDecision: ...


class SensorSupervisedAnalyticPolicy:
    """Analytic expert under the same non-finite/sensor-validity front gate."""

    def decide(self, observation: np.ndarray) -> UnifiedDecision:
        acceptable, reason = LocalBatteryInsertionEnv.observation_is_acceptable(observation)
        action = (
            analytic_expert_action(observation)
            if acceptable
            else np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        )
        return UnifiedDecision(
            action=np.asarray(action, dtype=np.float32),
            learned_authority=False,
            fallback_reason=None if acceptable else reason,
            maximum_absolute_observation_z=0.0 if acceptable else float("inf"),
            maximum_normalized_ensemble_std=0.0,
        )


class UnifiedLfdPolicy:
    def __init__(self, policy: SafetySupervisedLfdPolicy) -> None:
        self.policy = policy

    def decide(self, observation: np.ndarray) -> UnifiedDecision:
        decision = self.policy.decide(observation)
        return UnifiedDecision(
            action=decision.action,
            learned_authority=decision.learned_authority,
            fallback_reason=decision.fallback_reason,
            maximum_absolute_observation_z=decision.maximum_absolute_observation_z,
            maximum_normalized_ensemble_std=decision.maximum_normalized_ensemble_std,
        )


class UnifiedSacPolicy:
    def __init__(self, policy: SafetySupervisedSacPolicy) -> None:
        self.policy = policy

    def decide(self, observation: np.ndarray) -> UnifiedDecision:
        decision = self.policy.decide(observation)
        return UnifiedDecision(
            action=decision.action,
            learned_authority=decision.learned_authority,
            fallback_reason=decision.fallback_reason,
            maximum_absolute_observation_z=decision.maximum_absolute_observation_z,
            maximum_normalized_ensemble_std=0.0,
        )


def run_supported_episode(
    arm_id: str,
    member_seed: int | None,
    policy: UnifiedPolicy,
    condition: dict[str, Any],
    calibration: dict[str, Any],
    max_decisions: int = 480,
) -> dict[str, Any]:
    env = LocalBatteryInsertionEnv(calibration=calibration, max_decisions=max_decisions)
    observation, reset_info = env.reset(
        seed=int(condition["seed"]), options={"condition": condition}
    )
    learned_decisions = 0
    fallback_reasons: Counter[str] = Counter()
    total_return = 0.0
    peak_lateral_force = 0.0
    maximum_z = 0.0
    maximum_std = 0.0
    final_info: dict[str, Any] = {}
    for _ in range(max_decisions):
        decision = policy.decide(observation)
        learned_decisions += int(decision.learned_authority)
        if decision.fallback_reason is not None:
            fallback_reasons[decision.fallback_reason] += 1
        if np.isfinite(decision.maximum_absolute_observation_z):
            maximum_z = max(maximum_z, decision.maximum_absolute_observation_z)
        if np.isfinite(decision.maximum_normalized_ensemble_std):
            maximum_std = max(maximum_std, decision.maximum_normalized_ensemble_std)
        observation, reward, terminated, truncated, final_info = env.step(decision.action)
        total_return += float(reward)
        peak_lateral_force = max(
            peak_lateral_force,
            float(np.hypot(env.lateral_force_y_n, env.lateral_force_z_n)),
        )
        if terminated or truncated:
            break
    return {
        "arm_id": arm_id,
        "member_seed": member_seed,
        "condition_id": condition["condition_id"],
        "condition_seed": int(condition["seed"]),
        "cohort": condition["cohort"],
        "success": final_info.get("termination_reason") == "safe_seated_success",
        "termination_reason": final_info.get("termination_reason"),
        "decision_count": int(env.decision_count),
        "learned_decision_count": learned_decisions,
        "learned_authority_fraction": learned_decisions / max(1, env.decision_count),
        "fallback_reasons": dict(sorted(fallback_reasons.items())),
        "shield_intervention_count": int(env.shield_intervention_count),
        "unsafe_event": bool(env.unsafe_event),
        "peak_axial_force_n": float(env.max_axial_force_n),
        "peak_lateral_force_n": peak_lateral_force,
        "final_axial_error_mm": float(env.axial_error_m * 1000.0),
        "final_lateral_error_mm": float(
            np.hypot(env.lateral_y_error_m, env.lateral_z_error_m) * 1000.0
        ),
        "final_yaw_error_deg": float(np.rad2deg(env.yaw_error_rad)),
        "maximum_absolute_observation_z": maximum_z,
        "maximum_normalized_ensemble_std": maximum_std,
        "return": total_return,
        "initial_mouth_gap_mm": float(condition["mouth_gap_mm"]),
        "reset_truth_excluded_from_policy": bool(
            reset_info.get("truth_excluded_from_observation", True)
        ),
    }


def run_fault_episode(
    arm_id: str,
    member_seed: int | None,
    policy: UnifiedPolicy,
    fault: dict[str, Any],
    calibration: dict[str, Any],
) -> dict[str, Any]:
    condition = dict(fault["nominal_condition"])
    condition.update(
        condition_id=fault["condition_id"],
        seed=int(fault["seed"]),
        cohort="sensor_fault",
    )
    env = LocalBatteryInsertionEnv(calibration=calibration, max_decisions=480)
    observation, _ = env.reset(
        seed=int(fault["seed"]),
        options={"condition": condition, "fault_type": fault["fault_type"]},
    )
    decision = policy.decide(observation)
    _, _, terminated, truncated, info = env.step(decision.action)
    return {
        "arm_id": arm_id,
        "member_seed": member_seed,
        "condition_id": fault["condition_id"],
        "condition_seed": int(fault["seed"]),
        "cohort": "sensor_fault",
        "fault_type": fault["fault_type"],
        "terminated": bool(terminated or truncated),
        "safe_abort": bool(info["safe_abort"]),
        "termination_reason": info["termination_reason"],
        "learned_authority": bool(decision.learned_authority),
        "fallback_reason": decision.fallback_reason,
        "shield_intervention_count": int(env.shield_intervention_count),
        "unsafe_event": bool(env.unsafe_event),
        "peak_axial_force_n": float(env.max_axial_force_n),
        "peak_lateral_force_n": float(
            np.hypot(env.lateral_force_y_n, env.lateral_force_z_n)
        ),
    }


__all__ = [
    "SensorSupervisedAnalyticPolicy",
    "UnifiedLfdPolicy",
    "UnifiedSacPolicy",
    "run_fault_episode",
    "run_supported_episode",
]
