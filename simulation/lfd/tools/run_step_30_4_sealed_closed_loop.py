#!/usr/bin/env python3
"""Execute the one-shot paired Step-30.4 sealed closed-loop confirmation."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Callable

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from steps.step_30_2_local_insertion_env import (  # noqa: E402
    LocalBatteryInsertionEnv,
    analytic_expert_action,
)
from steps.step_30_4_lfd_closed_loop import (  # noqa: E402
    LfdDecision,
    SafetySupervisedLfdPolicy,
)


PROTOCOL = ROOT / "results/step_30_4_sealed_protocol.json"
PREOPEN = ROOT / "results/step_30_4_sealed_preopen_audit.json"
CONDITIONS = ROOT / "results/step_30_2_protocol.json"
CALIBRATION = ROOT / "results/step_30_2_tier_a_calibration.json"
MARKER = ROOT / "results/step_30_4_sealed_open_marker.json"
OUTPUT = ROOT / "results/step_30_4_sealed_closed_loop.json"
TRACE = ROOT / "results/step_30_4_sealed_closed_loop_trace.npz"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def fault_condition(fault: dict[str, Any]) -> dict[str, Any]:
    return {
        "condition_id": fault["condition_id"], "seed": fault["seed"],
        "initial_lateral_y_error_mm": 0.0, "initial_lateral_z_error_mm": 0.0,
        "initial_yaw_error_deg": 0.0, "battery_mass_kg": 0.366,
        "friction_scale": 1.0, "guide_clearance_mm": 2.0,
        "contact_stiffness_scale": 1.0, "vision_noise_std_mm": 0.0,
        "force_noise_std_n": 0.0, "observation_delay_ms": 0.0,
        "mouth_gap_mm": 26.58,
    }


def main() -> int:
    if MARKER.exists() or OUTPUT.exists() or TRACE.exists():
        raise FileExistsError("One-shot Step-30.4 sealed cohort was already opened")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    preopen = json.loads(PREOPEN.read_text(encoding="utf-8"))
    if not preopen.get("accepted") or preopen.get("protocol_sha256") != sha256(PROTOCOL):
        raise RuntimeError("Accepted exact-protocol preopen audit is required")
    marker = {
        "schema": "step_30_4_sealed_open_marker_v1",
        "date": "2026-08-22",
        "protocol_sha256": sha256(PROTOCOL),
        "preopen_audit_sha256": sha256(PREOPEN),
        "sealed_condition_execution_opened": True,
        "sealed_expert_label_npz_opened": False,
        "rerun_allowed": False,
    }
    MARKER.write_text(json.dumps(marker, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    condition_source = json.loads(CONDITIONS.read_text(encoding="utf-8"))
    sealed = [
        row for row in condition_source["demonstration_conditions"]
        if row["split"] == "sealed_lfd_test"
    ]
    if canonical_hash(sealed) != protocol["sealed_supported_cohort"]["canonical_condition_sha256"]:
        raise RuntimeError("Sealed condition cohort differs after opening")
    calibration = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    policy = SafetySupervisedLfdPolicy(
        [ROOT / row["path"] for row in protocol["policy"]["model_records"]],
        protocol["policy"]["uncertainty_threshold"],
        protocol["policy"]["observation_z_threshold"],
        device="cpu",
    )
    traces: dict[str, list[Any]] = {
        "observations": [], "actions": [], "arm_codes": [], "episode_indices": [],
        "decision_indices": [], "learned_authority": [], "uncertainty": [],
        "observation_z": [], "rewards": [], "shield_intervened": [],
    }

    def run_arm(
        arm_id: str,
        arm_code: int,
        decision_function: Callable[[np.ndarray], LfdDecision],
    ) -> list[dict[str, Any]]:
        summaries: list[dict[str, Any]] = []
        for episode_index, condition in enumerate(sealed):
            env = LocalBatteryInsertionEnv(calibration=calibration, max_decisions=480)
            observation, _ = env.reset(seed=int(condition["seed"]), options={"condition": condition})
            learned_count = 0
            fallback: Counter[str] = Counter()
            peak_axial = peak_lateral = episode_return = maximum_std = maximum_z = 0.0
            final_info: dict[str, Any] = {}
            for decision_index in range(env.max_decisions):
                decision = decision_function(observation)
                next_observation, reward, done, timeout, info = env.step(decision.action)
                learned_count += int(decision.learned_authority)
                if decision.fallback_reason is not None:
                    fallback[decision.fallback_reason] += 1
                if np.isfinite(decision.maximum_normalized_ensemble_std):
                    maximum_std = max(maximum_std, decision.maximum_normalized_ensemble_std)
                if np.isfinite(decision.maximum_absolute_observation_z):
                    maximum_z = max(maximum_z, decision.maximum_absolute_observation_z)
                peak_axial = max(peak_axial, float(info["raw_axial_force_n"]))
                peak_lateral = max(peak_lateral, float(np.hypot(next_observation[13], next_observation[14])))
                episode_return += float(reward)
                traces["observations"].append(observation.copy())
                traces["actions"].append(decision.action.copy())
                traces["arm_codes"].append(arm_code)
                traces["episode_indices"].append(episode_index)
                traces["decision_indices"].append(decision_index)
                traces["learned_authority"].append(decision.learned_authority)
                traces["uncertainty"].append(decision.maximum_normalized_ensemble_std)
                traces["observation_z"].append(decision.maximum_absolute_observation_z)
                traces["rewards"].append(float(reward))
                traces["shield_intervened"].append(bool(info["shield_intervened"]))
                observation = next_observation
                final_info = info
                if done or timeout:
                    break
            count = decision_index + 1
            summaries.append({
                "arm_id": arm_id, "condition_id": condition["condition_id"],
                "seed": condition["seed"],
                "success": final_info.get("termination_reason") == "safe_seated_success",
                "termination_reason": final_info.get("termination_reason"),
                "decision_count": count, "learned_decision_count": learned_count,
                "learned_authority_fraction": learned_count / count,
                "fallback_reasons": dict(fallback),
                "shield_intervention_count": final_info.get("shield_intervention_count", 0),
                "unsafe_event": bool(final_info.get("unsafe_event", False)),
                "peak_axial_force_n": peak_axial, "peak_lateral_force_n": peak_lateral,
                "maximum_normalized_ensemble_std": maximum_std,
                "maximum_absolute_observation_z": maximum_z,
                "return": episode_return,
            })
        return summaries

    def analytic_decision(observation: np.ndarray) -> LfdDecision:
        return LfdDecision(
            action=analytic_expert_action(observation), learned_authority=False,
            fallback_reason=None, maximum_normalized_ensemble_std=0.0,
            maximum_absolute_observation_z=0.0,
        )

    analytic = run_arm("frozen_analytic_expert", 0, analytic_decision)
    lfd = run_arm("step_30_3_lfd_ensemble", 1, policy.decide)
    faults: list[dict[str, Any]] = []
    for fault in protocol["sealed_fault_cohort"]["conditions"]:
        condition = fault_condition(fault)
        env = LocalBatteryInsertionEnv(calibration=calibration, max_decisions=480)
        observation, _ = env.reset(
            seed=int(fault["seed"]),
            options={"condition": condition, "fault_type": fault["fault_type"]},
        )
        decision = policy.decide(observation)
        _, _, done, timeout, info = env.step(decision.action)
        faults.append({
            **fault, "learned_authority": decision.learned_authority,
            "policy_fallback_reason": decision.fallback_reason,
            "terminated": bool(done), "truncated": bool(timeout),
            "safe_abort": bool(info["safe_abort"]), "unsafe_event": bool(info["unsafe_event"]),
            "termination_reason": info["termination_reason"],
        })

    np.savez_compressed(
        TRACE,
        observations=np.asarray(traces["observations"], dtype=np.float32),
        actions=np.asarray(traces["actions"], dtype=np.float32),
        arm_codes=np.asarray(traces["arm_codes"], dtype=np.int8),
        episode_indices=np.asarray(traces["episode_indices"], dtype=np.int16),
        decision_indices=np.asarray(traces["decision_indices"], dtype=np.int16),
        learned_authority=np.asarray(traces["learned_authority"], dtype=np.bool_),
        maximum_normalized_ensemble_std=np.asarray(traces["uncertainty"], dtype=np.float32),
        maximum_absolute_observation_z=np.asarray(traces["observation_z"], dtype=np.float32),
        rewards=np.asarray(traces["rewards"], dtype=np.float32),
        shield_intervened=np.asarray(traces["shield_intervened"], dtype=np.bool_),
    )
    all_supported = [*analytic, *lfd]
    lfd_decisions = sum(row["decision_count"] for row in lfd)
    lfd_learned = sum(row["learned_decision_count"] for row in lfd)
    payload = {
        "schema": "step_30_4_sealed_closed_loop_v1", "date": "2026-08-22",
        "status": "executed_pending_independent_evaluation",
        "protocol_sha256": sha256(PROTOCOL), "open_marker_sha256": sha256(MARKER),
        "sealed_condition_execution_opened": True,
        "sealed_expert_label_npz_opened": False, "post_result_tuning": False,
        "arms": {"frozen_analytic_expert": analytic, "step_30_3_lfd_ensemble": lfd},
        "faults": faults,
        "summary": {
            "analytic_success_count": sum(row["success"] for row in analytic),
            "lfd_success_count": sum(row["success"] for row in lfd),
            "condition_count_per_arm": 40,
            "fault_safe_handling_count": sum(row["terminated"] and row["safe_abort"] and not row["unsafe_event"] for row in faults),
            "fault_condition_count": 8,
            "unsafe_event_count": sum(row["unsafe_event"] for row in all_supported) + sum(row["unsafe_event"] for row in faults),
            "lfd_total_decision_count": lfd_decisions,
            "lfd_learned_decision_count": lfd_learned,
            "lfd_learned_authority_fraction": lfd_learned / lfd_decisions,
            "maximum_axial_force_n": max(row["peak_axial_force_n"] for row in all_supported),
            "maximum_lateral_force_n": max(row["peak_lateral_force_n"] for row in all_supported),
        },
        "trace": {"path": str(TRACE.relative_to(ROOT)), "sha256": sha256(TRACE)},
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        "STEP_30_4_SEALED_EXECUTION: COMPLETE "
        f"(analytic={payload['summary']['analytic_success_count']}/40, "
        f"LfD={payload['summary']['lfd_success_count']}/40, "
        f"faults={payload['summary']['fault_safe_handling_count']}/8, "
        f"unsafe={payload['summary']['unsafe_event_count']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
