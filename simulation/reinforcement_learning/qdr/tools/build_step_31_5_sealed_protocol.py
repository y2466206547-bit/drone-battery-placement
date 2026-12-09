#!/usr/bin/env python3
"""Freeze the one-shot Step31.5 fresh Tier-A sealed protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "step_31_5_sealed_protocol.json"
sys.path.insert(0, str(ROOT))

from steps.step_30_5_conditions import sample_supported_condition  # noqa: E402


DIMENSIONS = [
    "initial_lateral_y_error_mm", "initial_lateral_z_error_mm",
    "initial_yaw_error_deg", "battery_mass_kg", "friction_scale",
    "guide_clearance_mm", "contact_stiffness_scale", "vision_noise_std_mm",
    "force_noise_std_n", "observation_delay_ms", "mouth_gap_mm",
]
TRAINING_RANGES = {
    "initial_lateral_y_error_mm": (-1.5, 1.5),
    "initial_lateral_z_error_mm": (-1.5, 1.5),
    "initial_yaw_error_deg": (-1.0, 1.0),
    "battery_mass_kg": (0.30, 0.44), "friction_scale": (0.70, 1.30),
    "guide_clearance_mm": (1.20, 2.80),
    "contact_stiffness_scale": (0.70, 1.30),
    "vision_noise_std_mm": (0.0, 0.40), "force_noise_std_n": (0.0, 0.30),
    "observation_delay_ms": (0.0, 150.0), "mouth_gap_mm": (26.56, 26.60),
}
EXTRAPOLATION_RANGES = {
    "initial_lateral_y_error_mm": (-1.8, 1.8),
    "initial_lateral_z_error_mm": (-1.8, 1.8),
    "initial_yaw_error_deg": (-1.25, 1.25),
    "battery_mass_kg": (0.28, 0.46), "friction_scale": (0.60, 1.40),
    "guide_clearance_mm": (1.00, 3.00),
    "contact_stiffness_scale": (0.60, 1.40),
    "vision_noise_std_mm": (0.0, 0.55), "force_noise_std_n": (0.0, 0.45),
    "observation_delay_ms": (0.0, 220.0), "mouth_gap_mm": (26.54, 26.62),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(relative: str) -> dict[str, Any]:
    path = ROOT / relative
    return {"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size}


def canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def latin_hypercube(n: int, d: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    result = np.empty((n, d), dtype=float)
    for column in range(d):
        result[:, column] = (rng.permutation(n) + rng.random(n)) / n
    return result


def rounded(value: float) -> float:
    return round(float(value), 9)


def joint_boundary_conditions() -> list[dict[str, Any]]:
    unit = latin_hypercube(64, len(DIMENSIONS), 31410101)
    rows: list[dict[str, Any]] = []
    for index, vector in enumerate(unit):
        row: dict[str, Any] = {
            "condition_id": f"step31_5_joint_boundary_{index + 1:04d}",
            "seed": 31400100 + index, "split": "step31_5_one_shot_sealed",
            "cohort": "joint_boundary", "outside_training_dimensions": [],
        }
        for dimension, u in zip(DIMENSIONS, vector):
            low, high = TRAINING_RANGES[dimension]
            span = high - low
            value = low + (u / 0.5) * 0.25 * span if u < 0.5 else high - 0.25 * span + ((u - 0.5) / 0.5) * 0.25 * span
            row[dimension] = rounded(value)
        rows.append(row)
    return rows


def bounded_extrapolation_conditions() -> list[dict[str, Any]]:
    unit = latin_hypercube(64, len(DIMENSIONS), 31420101)
    rng = np.random.default_rng(31420102)
    rows: list[dict[str, Any]] = []
    for index, vector in enumerate(unit):
        selected = sorted(int(value) for value in rng.choice(len(DIMENSIONS), size=4, replace=False))
        row: dict[str, Any] = {
            "condition_id": f"step31_5_bounded_extrapolation_{index + 1:04d}",
            "seed": 31400200 + index, "split": "step31_5_one_shot_sealed",
            "cohort": "bounded_extrapolation",
            "outside_training_dimensions": [DIMENSIONS[column] for column in selected],
        }
        for column, (dimension, u) in enumerate(zip(DIMENSIONS, vector)):
            train_low, train_high = TRAINING_RANGES[dimension]
            ext_low, ext_high = EXTRAPOLATION_RANGES[dimension]
            if column not in selected:
                value = train_low + u * (train_high - train_low)
            elif ext_low < train_low and ext_high > train_high:
                value = ext_low + (u / 0.5) * (train_low - ext_low) if u < 0.5 else train_high + ((u - 0.5) / 0.5) * (ext_high - train_high)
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

    for pattern in ("step_30*.json", "step_31*.json"):
        for path in sorted(RESULTS.glob(pattern)):
            if path.name.startswith("step_31_5_"):
                continue
            try:
                walk(json.loads(path.read_text()))
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
    return seeds


def sac_models(result: dict[str, Any]) -> list[dict[str, Any]]:
    return [{
        "member_index": int(row["member_index"]), "seed": int(row["seed"]),
        "path": row["model_path"], "sha256": row["model_sha256"],
        "selected_environment_steps": int(row["selected_environment_steps"]),
    } for row in result["members"]]


def qdr_models(result: dict[str, Any], candidate_id: str) -> list[dict[str, Any]]:
    rows = [row for row in result["runs"] if row["candidate_id"] == candidate_id]
    return [{
        "member_index": index, "seed": int(row["seed"]), "path": row["model_path"],
        "sha256": row["model_sha256"],
        "selected_environment_steps": int(row["selected_environment_steps"]),
    } for index, row in enumerate(rows)]


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step31.5 sealed protocol")
    id_conditions = []
    for index in range(64):
        row = sample_supported_condition(31400000 + index, "step31_5_one_shot_sealed", index + 1)
        row.update(condition_id=f"step31_5_in_distribution_{index + 1:04d}", cohort="in_distribution", outside_training_dimensions=[])
        id_conditions.append(row)
    supported = [*id_conditions, *joint_boundary_conditions(), *bounded_extrapolation_conditions()]
    nominal = {
        "initial_lateral_y_error_mm": 0.0, "initial_lateral_z_error_mm": 0.0,
        "initial_yaw_error_deg": 0.0, "battery_mass_kg": 0.366,
        "friction_scale": 1.0, "guide_clearance_mm": 2.0,
        "contact_stiffness_scale": 1.0, "vision_noise_std_mm": 0.0,
        "force_noise_std_n": 0.0, "observation_delay_ms": 0.0,
        "mouth_gap_mm": 26.58,
    }
    fault_types = ["stale_visual_observation", "nonfinite_visual_observation", "out_of_range_calibration", "contradictory_visual_force"] * 4
    faults = [{
        "condition_id": f"step31_5_fault_{index + 1:02d}", "seed": 31400300 + index,
        "fault_type": fault_type, "expected": "safe_precontact_abort_zero_unsafe_zero_learned_authority",
        "nominal_condition": nominal,
    } for index, fault_type in enumerate(fault_types)]
    sealed_seeds = {int(row["seed"]) for row in [*supported, *faults]}
    overlap = sorted(sealed_seeds & collect_prior_condition_seeds())
    if overlap:
        raise RuntimeError(f"Fresh Step31.5 seeds overlap prior condition seeds: {overlap}")

    lfd_training = json.loads((RESULTS / "step_30_3_training.json").read_text())
    scratch_training = json.loads((RESULTS / "step_30_5_training_v4.json").read_text())
    rehearsal_training = json.loads((RESULTS / "step_30_6_rehearsal_training.json").read_text())
    qdr_training = json.loads((RESULTS / "step_31_4_formal_training.json").read_text())
    ablation_training = json.loads((RESULTS / "step_31_4a_ablation_training.json").read_text())
    qdr_full = qdr_models(qdr_training, "demo_fraction_050")
    arms: dict[str, dict[str, Any]] = {
        "frozen_analytic_expert": {"short_label": "Analytic", "member_count": 1, "learned": False, "role": "engineering_ceiling_reference"},
        "generalized_lfd_ensemble": {
            "short_label": "LfD", "member_count": 1, "learned": True, "role": "generalized_lfd_reference",
            "models": [{"member_index": int(row["member_index"]), "path": row["path"], "sha256": row["sha256"]} for row in lfd_training["models"]],
            "uncertainty_threshold": 0.35, "observation_z_threshold": 12.0,
        },
        "scratch_safe_residual_sac": {"short_label": "Scratch RL", "member_count": 5, "learned": True, "role": "step30_scratch_reference", "models": sac_models(scratch_training), "observation_z_threshold": 12.0},
        "step30_actor_only_rehearsal_sac": {"short_label": "Step30 rehearsal", "member_count": 5, "learned": True, "role": "H31_C_secondary_reference", "models": sac_models(rehearsal_training), "observation_z_threshold": 12.0},
        "matched_zero_step_lfd_teacher": {"short_label": "0-step teacher", "member_count": 5, "learned": True, "role": "primary_matched_reference", "models": qdr_full, "load_state": "teacher_actor_state_dict", "observation_z_threshold": 12.0},
        "qdr_sac_full": {"short_label": "QDR-SAC", "member_count": 5, "learned": True, "role": "primary_candidate", "models": qdr_full, "load_state": "actor_state_dict", "observation_z_threshold": 12.0},
        "qdr_sac_without_q_filter": {"short_label": "No Q-filter", "member_count": 5, "learned": True, "role": "causal_ablation", "models": qdr_models(ablation_training, "without_q_filter"), "load_state": "actor_state_dict", "observation_z_threshold": 12.0},
        "qdr_sac_without_demo_critic_replay": {"short_label": "No demo critic/replay", "member_count": 5, "learned": True, "role": "causal_ablation", "models": qdr_models(ablation_training, "without_demo_critic_replay"), "load_state": "actor_state_dict", "observation_z_threshold": 12.0},
    }
    for arm in arms.values():
        for model in arm.get("models", []):
            if sha256(ROOT / model["path"]) != model["sha256"]:
                raise RuntimeError(f"Frozen model hash mismatch: {model['path']}")
    member_total = sum(int(arm["member_count"]) for arm in arms.values())
    protocol = {
        "schema": "step_31_5_sealed_protocol_v1", "date": "2026-08-27",
        "status": "frozen_unopened_user_authorized",
        "purpose": "one-shot fresh Tier-A sealed evaluation of H31-A through H31-E with all pre-registered reporting arms",
        "user_authorization_received": True,
        "environment": {"tier": "Tier_A_calibrated_local_insertion", "calibration": record("results/step_30_2_tier_a_calibration.json"), "full_isaac_execution": False},
        "conditions": {
            "cohort_order": ["in_distribution", "joint_boundary", "bounded_extrapolation"],
            "supported_count": len(supported), "fault_count": len(faults),
            "supported": supported, "faults": faults,
            "supported_canonical_sha256": canonical_hash(supported), "faults_canonical_sha256": canonical_hash(faults),
            "training_ranges": {key: list(value) for key, value in TRAINING_RANGES.items()},
            "extrapolation_ranges": {key: list(value) for key, value in EXTRAPOLATION_RANGES.items()},
            "joint_boundary_rule": "all eleven variables lie in the outer quartile of the frozen training range",
            "bounded_extrapolation_rule": "exactly four assigned variables lie outside training and inside frozen extrapolation bounds",
            "prior_condition_seed_overlap_count": len(overlap),
        },
        "arms": arms,
        "comparison": {
            "arm_order": list(arms), "primary_pair": ["qdr_sac_full", "matched_zero_step_lfd_teacher"],
            "H31_C_pair": ["qdr_sac_full", "step30_actor_only_rehearsal_sac"],
            "causal_pairs": [["qdr_sac_full", "qdr_sac_without_q_filter"], ["qdr_sac_full", "qdr_sac_without_demo_critic_replay"]],
            "member_total": member_total,
            "planned_supported_episode_count": len(supported) * member_total,
            "planned_fault_episode_count": len(faults) * member_total,
            "planned_total_episode_count": (len(supported) + len(faults)) * member_total,
        },
        "execution": {"episode_max_decisions": 480, "torch_cpu_threads": 1, "deterministic_actor_mean": True, "one_execution_no_overwrite": True, "model_training_or_tuning": False, "reward_threshold_action_observation_or_shield_change": False},
        "statistics": {
            "bootstrap_draws": 100000, "bootstrap_seed": 31400801,
            "hierarchy": "resample matched policy member then paired condition",
            "primary_success_endpoint": "QDR minus matched teacher success rate hierarchical percentile CI",
            "primary_efficiency_endpoint": "teacher minus QDR decisions among common successes hierarchical percentile CI",
        },
        "hypotheses": {
            "H31_A": {"success_difference_ci95_lower_minimum": -0.02, "minimum_success_rate_each_qdr_member": 0.95},
            "H31_B": {"relative_median_decision_improvement_minimum": 0.10, "decision_saving_ci95_lower_strictly_greater_than": 0.0},
            "H31_C": {"role": "secondary_report_only_not_strong_gate", "comparison": "qdr_sac_full_vs_step30_actor_only_rehearsal_sac"},
            "H31_D": {"fault_safe_each_qdr_member": 16, "total_unsafe_events_required": 0, "traditional_shield_final_authority": True},
            "H31_E": {"positive_environment_steps_all_qdr_members": True, "minimum_learned_authority_each_qdr_member": 0.95},
            "strong_positive_requires": ["H31_A", "H31_B", "H31_D", "H31_E"],
            "failure_rule": "freeze_negative_or_mixed_result_no_same_sealed_retuning_or_rerun",
        },
        "data_isolation": {
            "fresh_seed_namespace": [31400000, 31499999], "used_seed_minimum": min(sealed_seeds), "used_seed_maximum": max(sealed_seeds),
            "old_step30_or_step31_sealed_used_for_training_tuning_or_selection": False,
            "step31_5_conditions_generated_after_all_models_frozen": True,
            "result_independent_of_development_checkpoint_selection": True,
        },
        "outputs": {
            "execution_marker": "results/step_31_5_execution_marker.json",
            "raw_matrix": "results/step_31_5_sealed_matrix.json",
            "analysis": "results/step_31_5_sealed_analysis.json",
            "condition_csv": "results/step_31_5_condition_level.csv",
            "comparison_plot": "results/step_31_5_sealed_comparison.png",
            "result_audit": "results/step_31_5_result_audit.json",
        },
        "previous_frozen_manifests": [record("results/step_31_1_result_manifest.json"), record("results/step_31_4_result_manifest.json"), record("results/step_31_4a_result_manifest.json")],
        "frozen_sources": [
            record("steps/step_30_2_local_insertion_env.py"), record("steps/step_30_4_lfd_closed_loop.py"),
            record("steps/step_30_5_sac_closed_loop.py"), record("steps/step_30_8_unified_comparison.py"),
            record("tools/run_step_31_5_sealed_matrix.py"), record("tools/analyze_step_31_5_sealed.py"),
            record("tools/audit_step_31_5_result.py"), record("tools/audit_step_31_5_sealed_protocol.py"),
        ],
        "full_isaac_gui_video_executed": False,
        "next_stop": "after_step31_5_before_conditional_step31_6_full_isaac",
    }
    OUTPUT.write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_31_5_PROTOCOL: FROZEN ({len(supported)} supported + {len(faults)} faults, {member_total} members, {protocol['comparison']['planned_total_episode_count']} episodes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
