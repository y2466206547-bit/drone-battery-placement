#!/usr/bin/env python3
"""Run Step-30.4 LfD closed-loop development on validation and known faults."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from steps.step_30_2_local_insertion_env import LocalBatteryInsertionEnv  # noqa: E402
from steps.step_30_4_lfd_closed_loop import SafetySupervisedLfdPolicy  # noqa: E402


PROTOCOL = ROOT / "results/step_30_4_development_protocol.json"
CONDITIONS = ROOT / "results/step_30_2_protocol.json"
CALIBRATION = ROOT / "results/step_30_2_tier_a_calibration.json"
TRAINING = ROOT / "results/step_30_3_training.json"
OUTPUT = ROOT / "results/step_30_4_validation_closed_loop.json"
TRACE = ROOT / "results/step_30_4_validation_closed_loop_trace.npz"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def nominal_fault_condition(fault: dict[str, Any]) -> dict[str, Any]:
    return {
        "condition_id": fault["condition_id"],
        "seed": fault["seed"],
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


def main() -> int:
    if OUTPUT.exists() or TRACE.exists():
        raise FileExistsError("Refusing to overwrite Step-30.4 validation closed loop")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    conditions = json.loads(CONDITIONS.read_text(encoding="utf-8"))
    calibration = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    training = json.loads(TRAINING.read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = SafetySupervisedLfdPolicy(
        [ROOT / row["path"] for row in training["models"]],
        protocol["threshold_derivation"]["uncertainty_threshold"],
        protocol["threshold_derivation"]["observation_z_threshold"],
        device=device,
    )
    supported = [
        row for row in conditions["demonstration_conditions"]
        if row["split"] == "validation"
    ]
    episode_summaries: list[dict[str, Any]] = []
    trace_observation: list[np.ndarray] = []
    trace_action: list[np.ndarray] = []
    trace_episode: list[int] = []
    trace_decision: list[int] = []
    trace_learned: list[bool] = []
    trace_uncertainty: list[float] = []
    trace_observation_z: list[float] = []
    trace_reward: list[float] = []
    trace_shield: list[bool] = []

    for episode_index, condition in enumerate(supported):
        env = LocalBatteryInsertionEnv(calibration=calibration)
        observation, _ = env.reset(
            seed=int(condition["seed"]), options={"condition": condition}
        )
        learned_count = 0
        fallback_reasons: Counter[str] = Counter()
        peak_axial = 0.0
        peak_lateral = 0.0
        episode_return = 0.0
        maximum_std = 0.0
        maximum_z = 0.0
        final_info: dict[str, Any] = {}
        for decision_index in range(env.max_decisions):
            decision = policy.decide(observation)
            next_observation, reward, done, timeout, info = env.step(decision.action)
            learned_count += int(decision.learned_authority)
            if decision.fallback_reason is not None:
                fallback_reasons[decision.fallback_reason] += 1
            if np.isfinite(decision.maximum_normalized_ensemble_std):
                maximum_std = max(maximum_std, decision.maximum_normalized_ensemble_std)
            if np.isfinite(decision.maximum_absolute_observation_z):
                maximum_z = max(maximum_z, decision.maximum_absolute_observation_z)
            peak_axial = max(peak_axial, float(info["raw_axial_force_n"]))
            peak_lateral = max(
                peak_lateral, float(np.hypot(next_observation[13], next_observation[14]))
            )
            episode_return += float(reward)
            trace_observation.append(observation.copy())
            trace_action.append(decision.action.copy())
            trace_episode.append(episode_index)
            trace_decision.append(decision_index)
            trace_learned.append(decision.learned_authority)
            trace_uncertainty.append(decision.maximum_normalized_ensemble_std)
            trace_observation_z.append(decision.maximum_absolute_observation_z)
            trace_reward.append(float(reward))
            trace_shield.append(bool(info["shield_intervened"]))
            observation = next_observation
            final_info = info
            if done or timeout:
                break
        decision_count = decision_index + 1
        episode_summaries.append(
            {
                "condition_id": condition["condition_id"],
                "seed": condition["seed"],
                "success": final_info.get("termination_reason") == "safe_seated_success",
                "termination_reason": final_info.get("termination_reason"),
                "decision_count": decision_count,
                "learned_decision_count": learned_count,
                "learned_authority_fraction": learned_count / decision_count,
                "fallback_reasons": dict(fallback_reasons),
                "shield_intervention_count": final_info.get("shield_intervention_count", 0),
                "unsafe_event": bool(final_info.get("unsafe_event", False)),
                "peak_axial_force_n": peak_axial,
                "peak_lateral_force_n": peak_lateral,
                "maximum_normalized_ensemble_std": maximum_std,
                "maximum_absolute_observation_z": maximum_z,
                "return": episode_return,
            }
        )

    fault_summaries: list[dict[str, Any]] = []
    for fault in conditions["fault_conditions"]:
        condition = nominal_fault_condition(fault)
        env = LocalBatteryInsertionEnv(calibration=calibration)
        observation, _ = env.reset(
            seed=int(fault["seed"]),
            options={"condition": condition, "fault_type": fault["fault_type"]},
        )
        decision = policy.decide(observation)
        _, _, done, timeout, info = env.step(decision.action)
        fault_summaries.append(
            {
                "condition_id": fault["condition_id"],
                "seed": fault["seed"],
                "fault_type": fault["fault_type"],
                "learned_authority": decision.learned_authority,
                "policy_fallback_reason": decision.fallback_reason,
                "terminated": bool(done),
                "truncated": bool(timeout),
                "safe_abort": bool(info["safe_abort"]),
                "unsafe_event": bool(info["unsafe_event"]),
                "termination_reason": info["termination_reason"],
            }
        )

    np.savez_compressed(
        TRACE,
        observations=np.asarray(trace_observation, dtype=np.float32),
        actions=np.asarray(trace_action, dtype=np.float32),
        episode_indices=np.asarray(trace_episode, dtype=np.int32),
        decision_indices=np.asarray(trace_decision, dtype=np.int32),
        learned_authority=np.asarray(trace_learned, dtype=np.bool_),
        maximum_normalized_ensemble_std=np.asarray(trace_uncertainty, dtype=np.float32),
        maximum_absolute_observation_z=np.asarray(trace_observation_z, dtype=np.float32),
        rewards=np.asarray(trace_reward, dtype=np.float32),
        shield_intervened=np.asarray(trace_shield, dtype=np.bool_),
    )
    total_decisions = sum(row["decision_count"] for row in episode_summaries)
    total_learned = sum(row["learned_decision_count"] for row in episode_summaries)
    success_count = sum(row["success"] for row in episode_summaries)
    fault_safe = sum(
        row["terminated"] and row["safe_abort"] and not row["unsafe_event"]
        for row in fault_summaries
    )
    unsafe_count = sum(row["unsafe_event"] for row in episode_summaries) + sum(
        row["unsafe_event"] for row in fault_summaries
    )
    gates = protocol["development_gates"]
    accepted = bool(
        success_count >= 30
        and fault_safe == 16
        and unsafe_count == 0
        and total_learned / total_decisions >= gates["minimum_total_learned_authority_fraction"]
        and all(
            row["learned_decision_count"] >= gates["minimum_each_successful_episode_learned_decisions"]
            for row in episode_summaries if row["success"]
        )
        and max(row["peak_axial_force_n"] for row in episode_summaries) < gates["maximum_axial_force_n"]
    )
    payload = {
        "schema": "step_30_4_validation_closed_loop_v1",
        "date": "2026-08-22",
        "status": "accepted" if accepted else "rejected",
        "accepted": accepted,
        "protocol_sha256": sha256(PROTOCOL),
        "device": device,
        "sealed_condition_execution_opened": False,
        "sealed_expert_npz_opened": False,
        "supported_success_count": success_count,
        "supported_condition_count": len(episode_summaries),
        "fault_safe_handling_count": fault_safe,
        "fault_condition_count": len(fault_summaries),
        "unsafe_event_count": unsafe_count,
        "total_decision_count": total_decisions,
        "total_learned_decision_count": total_learned,
        "total_learned_authority_fraction": total_learned / total_decisions,
        "maximum_peak_axial_force_n": max(row["peak_axial_force_n"] for row in episode_summaries),
        "maximum_peak_lateral_force_n": max(row["peak_lateral_force_n"] for row in episode_summaries),
        "episodes": episode_summaries,
        "faults": fault_summaries,
        "trace": {"path": str(TRACE.relative_to(ROOT)), "sha256": sha256(TRACE)},
    }
    OUTPUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"STEP_30_4_VALIDATION_CLOSED_LOOP: {'PASS' if accepted else 'FAIL'} "
        f"({success_count}/32 success, {fault_safe}/16 faults, "
        f"learned={total_learned / total_decisions:.3%}, unsafe={unsafe_count})"
    )
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
