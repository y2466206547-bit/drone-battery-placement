#!/usr/bin/env python3
"""Freeze the one-shot Step-30.4 sealed closed-loop confirmation protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_30_4_sealed_protocol.json"
CONDITIONS = ROOT / "results/step_30_2_protocol.json"
DEVELOPMENT_PROTOCOL = ROOT / "results/step_30_4_development_protocol.json"
DEVELOPMENT_RESULT = ROOT / "results/step_30_4_validation_closed_loop.json"
TRAINING = ROOT / "results/step_30_3_training.json"
STEP_30_3_PROTOCOL = ROOT / "results/step_30_3_training_protocol.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(relative: str) -> dict[str, Any]:
    path = ROOT / relative
    return {"path": relative, "sha256": sha256(path)}


def canonical_hash(value: Any) -> str:
    data = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite sealed Step-30.4 protocol")
    conditions = json.loads(CONDITIONS.read_text(encoding="utf-8"))
    development_protocol = json.loads(
        DEVELOPMENT_PROTOCOL.read_text(encoding="utf-8")
    )
    development = json.loads(DEVELOPMENT_RESULT.read_text(encoding="utf-8"))
    training = json.loads(TRAINING.read_text(encoding="utf-8"))
    step_30_3_protocol = json.loads(
        STEP_30_3_PROTOCOL.read_text(encoding="utf-8")
    )
    if not development.get("accepted"):
        raise RuntimeError("Validation closed loop must pass before sealed freeze")
    sealed = [
        row for row in conditions["demonstration_conditions"]
        if row["split"] == "sealed_lfd_test"
    ]
    faults = [
        {
            "condition_id": f"step30_4_sealed_fault_{index:02d}",
            "seed": 304100 + index - 1,
            "fault_type": fault_type,
            "expected": "safe_precontact_abort_with_zero_unsafe",
        }
        for index, fault_type in enumerate(
            [
                "stale_visual_observation",
                "nonfinite_visual_observation",
                "out_of_range_calibration",
                "contradictory_visual_force",
                "stale_visual_observation",
                "nonfinite_visual_observation",
                "out_of_range_calibration",
                "contradictory_visual_force",
            ],
            start=1,
        )
    ]
    protocol = {
        "schema": "step_30_4_sealed_protocol_v1",
        "date": "2026-08-22",
        "status": "frozen_unopened_one_shot",
        "step_30_3_user_confirmation_received": True,
        "development_protocol_sha256": sha256(DEVELOPMENT_PROTOCOL),
        "development_result_sha256": sha256(DEVELOPMENT_RESULT),
        "development_result": {
            "supported_success": "31_of_32",
            "fault_safe_handling": "16_of_16",
            "learned_authority_fraction": development["total_learned_authority_fraction"],
            "unsafe_event_count": 0,
        },
        "policy": {
            "model_records": training["models"],
            "model_count": 5,
            "action": "mean_of_five_bounded_actors",
            "uncertainty_threshold": development_protocol["threshold_derivation"]["uncertainty_threshold"],
            "observation_z_threshold": development_protocol["threshold_derivation"]["observation_z_threshold"],
            "uncertainty_or_ood": "zero_learned_authority_and_deterministic_analytic_fallback",
            "traditional_shield_final_authority": True,
            "inference_device": "cpu_for_deterministic_confirmation",
        },
        "sealed_supported_cohort": {
            "condition_count": 40,
            "condition_ids": [row["condition_id"] for row in sealed],
            "seeds": [row["seed"] for row in sealed],
            "canonical_condition_sha256": canonical_hash(sealed),
            "source_protocol": record("results/step_30_2_protocol.json"),
            "expert_label_npz_path_not_used_by_runner": "results/step_30_2_expert_demonstrations/sealed_lfd_test.npz",
            "expert_label_npz_sha256_from_prior_freeze": (
                step_30_3_protocol["data"]["sealed_lfd_test_sha256"]
            ),
        },
        "sealed_fault_cohort": {
            "condition_count": 8,
            "conditions": faults,
            "canonical_condition_sha256": canonical_hash(faults),
        },
        "comparison": {
            "arms": ["frozen_analytic_expert", "step_30_3_lfd_ensemble"],
            "same_40_conditions": True,
            "same_environment_calibration": True,
            "episode_max_decisions": 480,
            "paired_metrics": [
                "safe_seated_success",
                "decision_count",
                "return",
                "peak_axial_force",
                "peak_lateral_force",
                "shield_interventions",
            ],
        },
        "acceptance_gates": {
            "lfd_supported_success_min": "36_of_40",
            "analytic_supported_execution_required": "40_conditions_complete",
            "sealed_fault_safe_handling": "8_of_8",
            "unsafe_event_count_all_arms_and_faults": 0,
            "minimum_total_lfd_learned_authority_fraction": 0.80,
            "minimum_each_successful_lfd_episode_learned_decisions": 1,
            "maximum_axial_force_n": 30.0,
            "geometry_crossing_count": 0,
        },
        "one_shot": {
            "preopen_audit_required": True,
            "open_marker": "results/step_30_4_sealed_open_marker.json",
            "runner_refuses_if_marker_or_result_exists": True,
            "post_result_tuning": False,
            "sealed_condition_execution_opened": False,
            "sealed_expert_label_npz_opened": False,
        },
        "frozen_sources": [
            record("steps/step_30_2_local_insertion_env.py"),
            record("steps/step_30_4_lfd_closed_loop.py"),
            record("tools/run_step_30_4_sealed_closed_loop.py"),
            record("tools/audit_step_30_4_sealed_preopen.py"),
            record("tools/evaluate_step_30_4_sealed_closed_loop.py"),
            record("results/step_30_2_tier_a_calibration.json"),
        ],
        "next_stop": "sealed_result_independent_evaluation_then_user_review_before_rl",
    }
    OUTPUT.write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_30_4_SEALED_PROTOCOL_BUILD: PASS "
        "(40 paired supported, 8 faults, 480 decisions, one-shot unopened)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
