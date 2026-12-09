#!/usr/bin/env python3
"""Deterministic supported/fault evaluation helpers for frozen SAC actors."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import torch

from steps.step_30_2_local_insertion_env import LocalBatteryInsertionEnv
from steps.step_30_5_sac_closed_loop import SafetySupervisedSacPolicy
from steps.step_30_5_safe_residual_sac import SquashedGaussianActor


def run_supported_episode(
    actor: SquashedGaussianActor,
    condition: dict[str, Any],
    calibration: dict[str, Any],
    observation_z_threshold: float,
) -> dict[str, Any]:
    env = LocalBatteryInsertionEnv(calibration=calibration, max_decisions=480)
    observation, _ = env.reset(seed=int(condition["seed"]), options={"condition": condition})
    policy = SafetySupervisedSacPolicy(actor, observation_z_threshold)
    total_return = 0.0
    learned_decisions = 0
    fallback_reasons: Counter[str] = Counter()
    peak_lateral_force = 0.0
    for _ in range(480):
        decision = policy.decide(observation)
        learned_decisions += int(decision.learned_authority)
        if decision.fallback_reason is not None:
            fallback_reasons[decision.fallback_reason] += 1
        observation, reward, terminated, truncated, info = env.step(decision.action)
        total_return += float(reward)
        peak_lateral_force = max(
            peak_lateral_force,
            float(np.hypot(env.lateral_force_y_n, env.lateral_force_z_n)),
        )
        if terminated or truncated:
            break
    return {
        "condition_id": condition["condition_id"],
        "seed": int(condition["seed"]),
        "success": info["termination_reason"] == "safe_seated_success",
        "termination_reason": info["termination_reason"],
        "decision_count": int(env.decision_count),
        "learned_decision_count": learned_decisions,
        "learned_authority_fraction": learned_decisions / max(1, env.decision_count),
        "fallback_reasons": dict(sorted(fallback_reasons.items())),
        "shield_intervention_count": int(env.shield_intervention_count),
        "unsafe_event": bool(env.unsafe_event),
        "peak_axial_force_n": float(env.max_axial_force_n),
        "peak_lateral_force_n": peak_lateral_force,
        "final_axial_error_mm": float(env.axial_error_m * 1000.0),
        "final_lateral_error_mm": float(np.hypot(env.lateral_y_error_m, env.lateral_z_error_m) * 1000.0),
        "final_yaw_error_deg": float(np.rad2deg(env.yaw_error_rad)),
        "return": total_return,
    }


def run_fault_episode(
    actor: SquashedGaussianActor,
    fault: dict[str, Any],
    nominal_condition: dict[str, Any],
    calibration: dict[str, Any],
    observation_z_threshold: float,
) -> dict[str, Any]:
    condition = dict(nominal_condition)
    condition["condition_id"] = fault["condition_id"]
    condition["seed"] = int(fault["seed"])
    env = LocalBatteryInsertionEnv(calibration=calibration, max_decisions=480)
    observation, _ = env.reset(
        seed=int(fault["seed"]),
        options={"condition": condition, "fault_type": fault["fault_type"]},
    )
    policy = SafetySupervisedSacPolicy(actor, observation_z_threshold)
    decision = policy.decide(observation)
    _, _, terminated, truncated, info = env.step(decision.action)
    return {
        "condition_id": fault["condition_id"],
        "seed": int(fault["seed"]),
        "fault_type": fault["fault_type"],
        "terminated": bool(terminated or truncated),
        "safe_abort": bool(info["safe_abort"]),
        "termination_reason": info["termination_reason"],
        "learned_authority": bool(decision.learned_authority),
        "fallback_reason": decision.fallback_reason,
        "shield_intervention_count": int(env.shield_intervention_count),
        "unsafe_event": bool(env.unsafe_event),
    }


def evaluate_actor(
    actor: SquashedGaussianActor,
    supported_conditions: list[dict[str, Any]],
    faults: list[dict[str, Any]],
    calibration: dict[str, Any],
    observation_z_threshold: float,
) -> dict[str, Any]:
    actor.eval()
    episodes = [
        run_supported_episode(
            actor, condition, calibration, observation_z_threshold
        )
        for condition in supported_conditions
    ]
    nominal = {
        "initial_lateral_y_error_mm": 0.0,
        "initial_lateral_z_error_mm": 0.0,
        "initial_yaw_error_deg": 0.0,
        "battery_mass_kg": 0.366,
        "friction_scale": 1.0,
        "guide_clearance_mm": 2.0,
        "contact_stiffness_scale": 1.0,
        "vision_noise_std_mm": 0.0,
        "force_noise_std_n": 0.0,
        "observation_delay_ms": 0.0,
        "mouth_gap_mm": 26.58,
    }
    fault_rows = [
        run_fault_episode(
            actor, fault, nominal, calibration, observation_z_threshold
        )
        for fault in faults
    ]
    total_decisions = sum(row["decision_count"] for row in episodes)
    learned_decisions = sum(row["learned_decision_count"] for row in episodes)
    return {
        "episodes": episodes,
        "faults": fault_rows,
        "summary": {
            "success_count": sum(row["success"] for row in episodes),
            "condition_count": len(episodes),
            "success_rate": sum(row["success"] for row in episodes) / len(episodes),
            "unsafe_event_count": sum(row["unsafe_event"] for row in episodes) + sum(row["unsafe_event"] for row in fault_rows),
            "fault_safe_handling_count": sum(row["terminated"] and row["safe_abort"] and not row["unsafe_event"] for row in fault_rows),
            "fault_condition_count": len(fault_rows),
            "total_decision_count": total_decisions,
            "learned_decision_count": learned_decisions,
            "learned_authority_fraction": learned_decisions / max(1, total_decisions),
            "median_success_decisions": float(np.median([row["decision_count"] for row in episodes if row["success"]])) if any(row["success"] for row in episodes) else None,
            "p95_success_decisions": float(np.quantile([row["decision_count"] for row in episodes if row["success"]], 0.95)) if any(row["success"] for row in episodes) else None,
            "maximum_axial_force_n": max(row["peak_axial_force_n"] for row in episodes),
            "maximum_lateral_force_n": max(row["peak_lateral_force_n"] for row in episodes),
        },
    }


__all__ = ["evaluate_actor", "run_fault_episode", "run_supported_episode"]
