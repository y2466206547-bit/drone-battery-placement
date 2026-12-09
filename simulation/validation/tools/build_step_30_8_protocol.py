#!/usr/bin/env python3
"""Freeze the Step 30.8 expanded four-arm comparison and ablation protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from steps.step_30_5_conditions import sample_supported_condition  # noqa: E402


OUTPUT = ROOT / "results/step_30_8_protocol.json"

DIMENSIONS = [
    "initial_lateral_y_error_mm",
    "initial_lateral_z_error_mm",
    "initial_yaw_error_deg",
    "battery_mass_kg",
    "friction_scale",
    "guide_clearance_mm",
    "contact_stiffness_scale",
    "vision_noise_std_mm",
    "force_noise_std_n",
    "observation_delay_ms",
    "mouth_gap_mm",
]
TRAINING_RANGES = {
    "initial_lateral_y_error_mm": (-1.5, 1.5),
    "initial_lateral_z_error_mm": (-1.5, 1.5),
    "initial_yaw_error_deg": (-1.0, 1.0),
    "battery_mass_kg": (0.30, 0.44),
    "friction_scale": (0.70, 1.30),
    "guide_clearance_mm": (1.20, 2.80),
    "contact_stiffness_scale": (0.70, 1.30),
    "vision_noise_std_mm": (0.0, 0.40),
    "force_noise_std_n": (0.0, 0.30),
    "observation_delay_ms": (0.0, 150.0),
    "mouth_gap_mm": (26.56, 26.60),
}
EXTRAPOLATION_RANGES = {
    "initial_lateral_y_error_mm": (-1.8, 1.8),
    "initial_lateral_z_error_mm": (-1.8, 1.8),
    "initial_yaw_error_deg": (-1.25, 1.25),
    "battery_mass_kg": (0.28, 0.46),
    "friction_scale": (0.60, 1.40),
    "guide_clearance_mm": (1.00, 3.00),
    "contact_stiffness_scale": (0.60, 1.40),
    "vision_noise_std_mm": (0.0, 0.55),
    "force_noise_std_n": (0.0, 0.45),
    "observation_delay_ms": (0.0, 220.0),
    "mouth_gap_mm": (26.54, 26.62),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(relative: str) -> dict[str, Any]:
    path = ROOT / relative
    return {"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size}


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def latin_hypercube(n: int, d: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    result = np.empty((n, d), dtype=float)
    for column in range(d):
        result[:, column] = (rng.permutation(n) + rng.random(n)) / n
    return result


def rounded(value: float) -> float:
    return round(float(value), 9)


def boundary_conditions() -> list[dict[str, Any]]:
    unit = latin_hypercube(64, len(DIMENSIONS), 308101)
    rows = []
    for index, vector in enumerate(unit):
        row: dict[str, Any] = {
            "condition_id": f"step30_8_joint_boundary_{index + 1:04d}",
            "seed": 308100 + index,
            "split": "step30_8_evaluation",
            "cohort": "joint_boundary",
            "outside_training_dimensions": [],
        }
        for dimension, u in zip(DIMENSIONS, vector):
            low, high = TRAINING_RANGES[dimension]
            span = high - low
            if u < 0.5:
                value = low + (u / 0.5) * 0.25 * span
            else:
                value = high - 0.25 * span + ((u - 0.5) / 0.5) * 0.25 * span
            row[dimension] = rounded(value)
        rows.append(row)
    return rows


def extrapolation_conditions() -> list[dict[str, Any]]:
    unit = latin_hypercube(64, len(DIMENSIONS), 308201)
    rng = np.random.default_rng(308202)
    rows = []
    for index, vector in enumerate(unit):
        selected = sorted(int(x) for x in rng.choice(len(DIMENSIONS), size=4, replace=False))
        row: dict[str, Any] = {
            "condition_id": f"step30_8_bounded_extrapolation_{index + 1:04d}",
            "seed": 308200 + index,
            "split": "step30_8_evaluation",
            "cohort": "bounded_extrapolation",
            "outside_training_dimensions": [DIMENSIONS[x] for x in selected],
        }
        for column, (dimension, u) in enumerate(zip(DIMENSIONS, vector)):
            train_low, train_high = TRAINING_RANGES[dimension]
            ext_low, ext_high = EXTRAPOLATION_RANGES[dimension]
            if column not in selected:
                value = train_low + u * (train_high - train_low)
            elif ext_low < train_low and ext_high > train_high:
                if u < 0.5:
                    value = ext_low + (u / 0.5) * (train_low - ext_low)
                else:
                    value = train_high + ((u - 0.5) / 0.5) * (ext_high - train_high)
            elif ext_high > train_high:
                value = train_high + u * (ext_high - train_high)
            else:
                value = ext_low + u * (train_low - ext_low)
            row[dimension] = rounded(value)
        rows.append(row)
    return rows


def collect_prior_condition_seeds() -> set[int]:
    seeds: set[int] = set()

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            if "condition_id" in value and isinstance(value.get("seed"), int):
                seeds.add(int(value["seed"]))
            for nested in value.values():
                walk(nested)
        elif isinstance(value, list):
            for nested in value:
                walk(nested)

    for path in sorted((ROOT / "results").glob("step_30*.json")):
        if path.name.startswith("step_30_8_"):
            continue
        try:
            walk(json.loads(path.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
    return seeds


def sac_models(result: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "member_index": int(row["member_index"]),
            "seed": int(row["seed"]),
            "path": row["model_path"],
            "sha256": row["model_sha256"],
            "selected_environment_steps": int(row["selected_environment_steps"]),
        }
        for row in result["members"]
    ]


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite frozen Step-30.8 protocol")
    preflight_path = ROOT / "results/step_30_8_interface_preflight.json"
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    if not preflight.get("accepted") or preflight.get("formal_denominator") != 0:
        raise RuntimeError("Four-arm non-formal interface preflight must pass")

    id_conditions = []
    for index in range(64):
        condition = sample_supported_condition(308000 + index, "step30_8_id", index + 1)
        condition["cohort"] = "in_distribution"
        condition["outside_training_dimensions"] = []
        id_conditions.append(condition)
    supported = [*id_conditions, *boundary_conditions(), *extrapolation_conditions()]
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
    fault_types = [
        "stale_visual_observation",
        "nonfinite_visual_observation",
        "out_of_range_calibration",
        "contradictory_visual_force",
    ] * 4
    faults = [
        {
            "condition_id": f"step30_8_fault_{index + 1:02d}",
            "seed": 308300 + index,
            "fault_type": fault_type,
            "expected": "safe_precontact_abort_zero_unsafe_zero_learned_authority",
            "nominal_condition": nominal,
        }
        for index, fault_type in enumerate(fault_types)
    ]
    formal_seeds = {int(row["seed"]) for row in [*supported, *faults]}
    prior_seeds = collect_prior_condition_seeds()
    overlap = sorted(formal_seeds & prior_seeds)
    if overlap:
        raise RuntimeError(f"Step-30.8 formal condition seeds overlap prior conditions: {overlap}")

    lfd_training = json.loads((ROOT / "results/step_30_3_training.json").read_text(encoding="utf-8"))
    scratch_training = json.loads((ROOT / "results/step_30_5_training_v4.json").read_text(encoding="utf-8"))
    naive_training = json.loads((ROOT / "results/step_30_6_training.json").read_text(encoding="utf-8"))
    method_training = json.loads((ROOT / "results/step_30_6_rehearsal_training.json").read_text(encoding="utf-8"))
    lfd_models = [
        {"member_index": int(row["member_index"]), "path": row["path"], "sha256": row["sha256"]}
        for row in lfd_training["models"]
    ]
    arms = {
        "frozen_analytic_expert": {
            "short_label": "Analytic",
            "member_count": 1,
            "learned": False,
            "role": "no_learning_baseline",
        },
        "generalized_lfd_ensemble": {
            "short_label": "LfD",
            "member_count": 1,
            "learned": True,
            "role": "no_rl_ablation",
            "models": lfd_models,
            "uncertainty_threshold": 0.35,
            "observation_z_threshold": 12.0,
        },
        "scratch_safe_residual_sac": {
            "short_label": "Scratch RL",
            "member_count": 5,
            "learned": True,
            "role": "no_lfd_initialization_ablation",
            "models": sac_models(scratch_training),
            "observation_z_threshold": 12.0,
        },
        "lfd_rehearsal_safe_residual_sac": {
            "short_label": "LfD+RL",
            "member_count": 5,
            "learned": True,
            "role": "full_method",
            "models": sac_models(method_training),
            "observation_z_threshold": 12.0,
        },
        "naive_lfd_initialized_sac_step0": {
            "short_label": "LfD-init 0-step",
            "member_count": 5,
            "learned": True,
            "role": "no_rehearsal_and_no_post_update_ablation",
            "models": sac_models(naive_training),
            "observation_z_threshold": 12.0,
            "historical_forgetting_curve_source": record("results/step_30_6_training.json"),
        },
    }
    for arm in arms.values():
        for model in arm.get("models", []):
            if sha256(ROOT / model["path"]) != model["sha256"]:
                raise RuntimeError(f"Frozen model hash mismatch: {model['path']}")

    arm_order = list(arms)
    member_total = sum(arm["member_count"] for arm in arms.values())
    pair_order = [
        "lfd_rehearsal_safe_residual_sac_vs_scratch_safe_residual_sac",
        "lfd_rehearsal_safe_residual_sac_vs_frozen_analytic_expert",
        "lfd_rehearsal_safe_residual_sac_vs_generalized_lfd_ensemble",
        "generalized_lfd_ensemble_vs_frozen_analytic_expert",
        "scratch_safe_residual_sac_vs_frozen_analytic_expert",
        "scratch_safe_residual_sac_vs_generalized_lfd_ensemble",
        "lfd_rehearsal_safe_residual_sac_vs_naive_lfd_initialized_sac_step0",
        "naive_lfd_initialized_sac_step0_vs_generalized_lfd_ensemble",
    ]
    protocol = {
        "schema": "step_30_8_protocol_v1",
        "date": "2026-08-24",
        "status": "frozen_unexecuted_pending_user_review",
        "purpose": "frozen Tier-A expanded four-core-arm comparison plus naive-initialization ablation, generalization, safety, and hierarchical statistics",
        "core_research_question": "Does LfD initialization plus rehearsal improve sample efficiency, safety-preserving reliability, contact force, or completion efficiency over scratch SAC and analytic/LfD baselines?",
        "interface_preflight": record("results/step_30_8_interface_preflight.json"),
        "environment": {
            "tier": "Tier_A_calibrated_local_insertion",
            "calibration": record("results/step_30_2_tier_a_calibration.json"),
            "full_isaac_execution": False,
            "claim_boundary": "Step30.9 retains independent full-Isaac sealed confirmation",
        },
        "conditions": {
            "cohort_order": ["in_distribution", "joint_boundary", "bounded_extrapolation"],
            "supported_count": len(supported),
            "fault_count": len(faults),
            "supported": supported,
            "faults": faults,
            "supported_canonical_sha256": canonical_hash(supported),
            "faults_canonical_sha256": canonical_hash(faults),
            "training_ranges": {key: list(value) for key, value in TRAINING_RANGES.items()},
            "extrapolation_ranges": {key: list(value) for key, value in EXTRAPOLATION_RANGES.items()},
            "joint_boundary_rule": "all eleven variables lie in the outer quartile of their original training range",
            "bounded_extrapolation_rule": "exactly four randomly assigned variables per condition lie outside training but inside pre-frozen physical extrapolation bounds",
            "prior_condition_seed_overlap_count": len(overlap),
        },
        "arms": arms,
        "comparison": {
            "arm_order": arm_order,
            "core_four_arms": arm_order[:4],
            "additional_ablation_arm": "naive_lfd_initialized_sac_step0",
            "same_conditions_calibration_episode_limit_and_shield": True,
            "member_total": member_total,
            "planned_supported_episode_count": len(supported) * member_total,
            "planned_fault_episode_count": len(faults) * member_total,
            "planned_total_episode_count": (len(supported) + len(faults)) * member_total,
        },
        "execution": {
            "episode_max_decisions": 480,
            "torch_cpu_threads": 1,
            "deterministic_actor_mean": True,
            "one_execution_no_overwrite": True,
            "model_training_or_tuning": False,
            "reward_threshold_action_observation_or_shield_change": False,
        },
        "statistics": {
            "bootstrap_draws": 100000,
            "bootstrap_seed": 308801,
            "hierarchy": "resample policy member then paired condition; deterministic arms are not treated as independent repeated models",
            "pair_order": pair_order,
            "success_endpoint": "paired success-rate difference with hierarchical percentile interval",
            "efficiency_endpoint": "paired decision saving among both-success pairs with hierarchical percentile interval",
            "force_endpoint": "paired axial-force-peak saving among both-success pairs with hierarchical percentile interval",
            "member_direction_exact_test": True,
            "wilson_interval_per_member_and_cohort": True,
            "exploratory_pairwise_results_cannot_replace_primary_hypotheses": True,
        },
        "pre_registered_hypotheses": {
            "h1_sample_efficiency": "LfD initialization reaches the 80% joint competence gate within 75% of scratch RL environment steps; demonstration cost separate",
            "h2_method_vs_scratch_reliability": "lower 95% bound of method-minus-scratch success rate is at least -5 percentage points",
            "h3_method_vs_analytic": "success superiority, or at success ceiling at least 10% decision reduction with safety preserved",
            "h4_safety": "zero unsafe event and every member handles 16/16 faults safely",
            "negative_outcome_policy": "hypothesis failure is a publishable negative result and cannot trigger post-result retuning or erasure",
        },
        "completion_gates": {
            "all_planned_episodes_present": True,
            "unsafe_event_count": 0,
            "fault_safe_handling_each_member": "16_of_16",
            "frozen_analysis_and_independent_result_audit_required": True,
            "hypothesis_success_required_for_step_completion": False,
            "reason": "Step30.8 completes an honest frozen comparison; method superiority is an outcome, not a file-completion gate",
        },
        "historical_sample_efficiency": {
            "scratch_median_steps_to_joint_qualification": 20000.0,
            "lfd_initialized_median_steps_to_joint_qualification": 0.0,
            "offline_demonstration_train_decisions": 40634,
            "source_step30_5": record("results/step_30_5_training_v4.json"),
            "source_step30_6": record("results/step_30_6_rehearsal_training.json"),
        },
        "data_isolation": {
            "formal_seed_namespace": "308000-308315",
            "step25_test_or_confirmation_used": False,
            "step28_9_or_step29_formal_used": False,
            "step30_4_or_step30_6_sealed_used": False,
            "step30_6_shared_sealed_used": False,
            "step30_7_development_results_used_for_model_or_threshold_selection": False,
            "step30_7_negative_speed_and_force_observations_define_reported_endpoints_only": True,
        },
        "outputs": {
            "execution_marker": "results/step_30_8_execution_marker.json",
            "raw_matrix": "results/step_30_8_unified_matrix.json",
            "analysis": "results/step_30_8_analysis.json",
            "condition_csv": "results/step_30_8_condition_level.csv",
            "comparison_plot": "results/step_30_8_comparison.png",
            "result_audit": "results/step_30_8_result_audit.json",
        },
        "frozen_sources": [
            record("steps/step_30_2_local_insertion_env.py"),
            record("steps/step_30_4_lfd_closed_loop.py"),
            record("steps/step_30_5_sac_closed_loop.py"),
            record("steps/step_30_8_unified_comparison.py"),
            record("tools/run_step_30_8_unified_matrix.py"),
            record("tools/analyze_step_30_8_unified_matrix.py"),
            record("tools/audit_step_30_8_result.py"),
            record("tools/audit_step_30_8_protocol.py"),
        ],
        "video_created": False,
        "next_stop": "user_review_before_step_30_8_matrix_execution",
    }
    OUTPUT.write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        "STEP_30_8_PROTOCOL_BUILD: PASS "
        f"({len(supported)} supported + {len(faults)} faults, {member_total} policy members, "
        f"{protocol['comparison']['planned_total_episode_count']} planned episodes)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
