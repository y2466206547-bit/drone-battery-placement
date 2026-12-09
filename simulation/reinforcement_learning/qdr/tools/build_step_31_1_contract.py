#!/usr/bin/env python3
"""Freeze the Step31.1 research/data contract without training or simulation."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CONTRACT_PATH = RESULTS / "step_31_1_ai_method_contract.json"
FEASIBILITY_PATH = RESULTS / "step_31_1_data_feasibility_audit.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_record(relative: str) -> dict[str, object]:
    path = ROOT / relative
    return {"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size}


def inspect_npz(relative: str) -> dict[str, object]:
    path = ROOT / relative
    required = [
        "observations", "actions", "next_observations", "rewards",
        "terminated", "truncated", "episode_seeds", "episode_indices",
        "decision_indices",
    ]
    with np.load(path, allow_pickle=False) as data:
        arrays = {name: data[name] for name in required}
        row_count = int(arrays["observations"].shape[0])
        return {
            "path": relative,
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
            "keys": sorted(data.files),
            "required_keys_present": all(name in data.files for name in required),
            "shapes": {name: list(value.shape) for name, value in arrays.items()},
            "dtypes": {name: str(value.dtype) for name, value in arrays.items()},
            "row_count": row_count,
            "all_rows_aligned": all(value.shape[0] == row_count for value in arrays.values()),
            "all_numeric_values_finite": all(
                bool(np.isfinite(value).all())
                for value in arrays.values()
                if np.issubdtype(value.dtype, np.number)
            ),
            "observation_dimension": int(arrays["observations"].shape[1]),
            "action_dimension": int(arrays["actions"].shape[1]),
            "terminated_count": int(np.count_nonzero(arrays["terminated"])),
            "truncated_count": int(np.count_nonzero(arrays["truncated"])),
            "unique_episode_count": int(np.unique(arrays["episode_indices"]).size),
            "unique_seed_count": int(np.unique(arrays["episode_seeds"]).size),
        }


def namespace_collisions() -> list[dict[str, object]]:
    pattern = re.compile(r"(?<!\d)(31\d{6})(?!\d)")
    collisions: list[dict[str, object]] = []
    excluded = {
        CONTRACT_PATH.resolve(),
        FEASIBILITY_PATH.resolve(),
        (RESULTS / "step_31_definition.md").resolve(),
        Path(__file__).resolve(),
        (ROOT / "tools/audit_step_31_1_contract.py").resolve(),
    }
    candidates: list[Path] = []
    for directory in [ROOT / "steps", ROOT / "tools"]:
        candidates.extend(directory.rglob("*"))
    for suffix in ["*.json", "*.md", "*.txt", "*.csv"]:
        candidates.extend((ROOT / "results").glob(suffix))
    candidates.extend([
        ROOT / "README.md", ROOT / "PROJECT_STATUS.md", ROOT / "PAPER_LOGIC.md",
        ROOT / "RESEARCH_ROADMAP.md", ROOT / "STEP_30_LOG.md",
    ])
    for path in candidates:
        if not path.is_file() or path.resolve() in excluded:
            continue
        if path.suffix.lower() not in {".py", ".json", ".md", ".txt", ".csv"}:
            continue
        # Seed registries and protocols are small text artifacts.  Raw traces and
        # generated matrices are intentionally excluded from this static registry scan.
        if path.stat().st_size > 5_000_000:
            continue
        try:
            text = path.read_text(errors="strict")
        except (UnicodeDecodeError, OSError):
            continue
        for line_number, line in enumerate(text.splitlines(), 1):
            if "seed" not in line.lower() and "namespace" not in line.lower():
                continue
            for match in pattern.finditer(line):
                value = int(match.group(1))
                if 31_000_000 <= value <= 31_999_999:
                    collisions.append({
                        "path": str(path.relative_to(ROOT)),
                        "line": line_number,
                        "value": value,
                    })
    return collisions


def main() -> int:
    if CONTRACT_PATH.exists() or FEASIBILITY_PATH.exists():
        raise FileExistsError("Step31.1 frozen outputs already exist")

    train = inspect_npz("results/step_30_2_expert_demonstrations/train.npz")
    validation = inspect_npz("results/step_30_2_expert_demonstrations/validation.npz")
    collisions = namespace_collisions()
    rehearsal_source = (ROOT / "steps/step_30_6_demo_rehearsal_sac.py").read_text()
    protocol = json.loads((RESULTS / "step_30_6_rehearsal_training_protocol.json").read_text())
    step30_manifest = json.loads((RESULTS / "step_30_2_manifest.json").read_text())
    sealed_entry = next(
        row for row in step30_manifest["artifacts"]
        if row["path"].endswith("sealed_lfd_test.npz")
    )

    feasibility_checks = {
        "train_required_transition_fields": train["required_keys_present"],
        "validation_required_transition_fields": validation["required_keys_present"],
        "train_rows_aligned": train["all_rows_aligned"],
        "validation_rows_aligned": validation["all_rows_aligned"],
        "train_all_finite": train["all_numeric_values_finite"],
        "validation_all_finite": validation["all_numeric_values_finite"],
        "train_interface_22_observation_6_action": train["observation_dimension"] == 22 and train["action_dimension"] == 6,
        "validation_interface_22_observation_6_action": validation["observation_dimension"] == 22 and validation["action_dimension"] == 6,
        "train_has_terminal_episodes": train["terminated_count"] > 0,
        "validation_has_terminal_episodes": validation["terminated_count"] > 0,
        "train_hash_matches_step30_freeze": train["sha256"] == "df28c9f94f49d1e4d127f40caac6bbd2e8c6e78314bb2e9595e13f77905941bf",
        "validation_hash_matches_step30_freeze": validation["sha256"] == "02727412a5f542c11edc2a33e7dea941ba97f50904bda23ea91547e5a8969ce1",
        "sealed_content_not_loaded": True,
        "sealed_identity_inherited_from_frozen_manifest": sealed_entry["sha256"] == "f791a18f4840c52e01350e72ef766c2977059dca5b3567d9fcaf557a62cf3c79",
        "current_rehearsal_explicitly_actor_only": "critic_rehearsal\": False" in rehearsal_source,
        "current_protocol_critics_random": protocol["algorithm"]["critic_initialization"].startswith("random"),
        "fresh_step31_namespace_has_no_preexisting_collision": len(collisions) == 0,
    }
    feasibility = {
        "schema": "step_31_1_data_feasibility_audit_v1",
        "date": "2026-08-27",
        "status": "frozen_before_algorithm_implementation",
        "passed": all(feasibility_checks.values()),
        "passed_count": sum(feasibility_checks.values()),
        "check_count": len(feasibility_checks),
        "checks": feasibility_checks,
        "train": train,
        "validation": validation,
        "sealed_reference": {
            "path": sealed_entry["path"],
            "sha256_from_step_30_2_manifest": sealed_entry["sha256"],
            "bytes_from_step_30_2_manifest": sealed_entry["bytes"],
            "content_loaded_or_rehashed_in_step_31_1": False,
            "permission": "forbidden_for_step31_training_tuning_selection",
        },
        "namespace_scan": {
            "reserved_range": [31_000_000, 31_999_999],
            "scope": "steps_tools_top_level_documents_and_text_results_up_to_5MB",
            "preexisting_collisions": collisions,
        },
        "no_training_or_simulation_executed": True,
    }
    if not feasibility["passed"]:
        raise RuntimeError(f"Step31.1 feasibility failed: {feasibility_checks}")

    contract = {
        "schema": "step_31_1_ai_method_contract_v1",
        "date": "2026-08-27",
        "status": "frozen_before_step31_2_implementation",
        "graduation_priority": "master_thesis_and_graduation_over_conference_paper_over_engineering_delivery",
        "research_question": "Can demonstration-transition critic learning, fixed demonstration replay, and conservative Q-filtered behavior anchoring preserve a strong zero-step LfD policy while nonzero safe residual RL improves insertion efficiency?",
        "working_method_name": "QDR-SAC",
        "method_long_name": "Q-filtered Demonstration-Replay Safe Residual SAC",
        "observed_step30_gap": {
            "zero_step_lfd_init_success_rate_percent": 99.38,
            "actor_only_rehearsal_sac_success_rate_percent": 87.71,
            "post_update_change_percentage_points": -11.67,
            "current_demo_use": "actor_only_supervised_rehearsal",
            "current_critic_demo_transition_learning": False,
        },
        "scope": {
            "operation_segment": "pre_entry_align_new_to_safe_seated_local_visual_force_compliant_insertion",
            "observation_dimension": 22,
            "action_dimension": 6,
            "global_path_or_old_battery_control_learned": False,
            "full_swap_end_to_end_rl": False,
            "traditional_shield_final_authority": True,
            "reward_observation_action_and_safety_interfaces_frozen_from_step30": True,
        },
        "method_components": [
            "frozen_lfd_teacher_and_actor_mean_initialization",
            "twin_critic_warmstart_from_full_train_demonstration_transitions",
            "fixed_fraction_train_demonstration_replay_mixed_with_new_online_replay",
            "conservative_min_twin_q_filter_for_teacher_behavior_anchor",
            "q_scale_normalized_anchor_strength",
            "non_bypassable_step30_traditional_safety_shield",
        ],
        "innovation_boundary": {
            "not_claimed_as_new": [
                "demonstration_replay", "q_filter", "behavior_cloning_regularization",
                "offline_to_online_reuse", "advantage_or_q_weighted_behavior_update",
            ],
            "claimable_if_supported": "task_mechanism_evidence_contribution_for_reliability_preserving_visual_force_safe_residual_rl_in_drone_battery_insertion",
            "must_include_causal_ablations": True,
        },
        "literature": [
            {"key": "DDPGfD_Q_filter", "url": "https://arxiv.org/abs/1709.10089"},
            {"key": "TD3_BC", "url": "https://proceedings.neurips.cc/paper_files/paper/2021/hash/a8166da05c5a094f7dc03724b41886e5-Abstract.html"},
            {"key": "AWAC", "url": "https://arxiv.org/abs/2006.09359"},
            {"key": "RLPD", "url": "https://proceedings.mlr.press/v202/ball23a.html"},
        ],
        "data_permissions": {
            "training_allowed": [
                "results/step_30_2_expert_demonstrations/train.npz",
                "new_step31_online_training_streams",
            ],
            "development_selection_only": [
                "results/step_30_2_expert_demonstrations/validation.npz",
                "new_step31_bounded_development_conditions",
            ],
            "forbidden_for_training_tuning_or_checkpoint_selection": [
                "results/step_30_2_expert_demonstrations/sealed_lfd_test.npz",
                "all_step30_5_step30_6_shared_sealed_conditions_and_results",
                "all_step30_8_formal_expanded_conditions_and_results",
                "all_step30_9_r1_r2_conditions_and_results",
                "future_step31_5_one_shot_sealed_before_checkpoint_freeze",
            ],
            "old_frozen_results_use": "reporting_and_pre_registered_comparison_only",
            "sealed_failure_rule": "freeze_result_no_same_set_retuning_or_rerun",
        },
        "seed_namespaces": {
            "all_step31": [31_000_000, 31_999_999],
            "synthetic_unit": [31_000_000, 31_099_999],
            "bounded_tuning": [31_100_000, 31_199_999],
            "formal_training": [31_200_000, 31_299_999],
            "development_evaluation": [31_300_000, 31_399_999],
            "one_shot_sealed_tier_a": [31_400_000, 31_499_999],
            "conditional_full_isaac_local_insertion": [31_500_000, 31_599_999],
        },
        "bounded_development": {
            "candidate_count_maximum": 2,
            "new_seed_count_per_candidate": 2,
            "only_searched_parameter": "demonstration_minibatch_fraction",
            "candidate_values": [0.25, 0.50],
            "all_other_numbers_frozen_before_any_step31_training": True,
            "no_search_expansion_after_results": True,
        },
        "formal_training": {
            "seed_count": 5,
            "maximum_environment_steps_per_seed": 80_000,
            "checkpoint_must_have_positive_environment_steps": True,
            "same_step30_interface_reward_shield_and_primary_architecture": True,
            "no_sealed_access_during_training_or_selection": True,
        },
        "primary_hypotheses": {
            "H31_A_reliability_preservation": {
                "comparison": "selected_qdr_sac_minus_matched_zero_step_lfd_teacher",
                "hierarchical_bootstrap_95ci_lower_percentage_points_minimum": -2.0,
                "minimum_point_success_rate_each_member_percent": 95.0,
            },
            "H31_B_efficiency": {
                "paired_common_success_teacher_minus_candidate_median_relative_improvement_minimum": 0.10,
                "hierarchical_bootstrap_95ci_lower_decisions_strictly_greater_than": 0,
            },
            "H31_C_actor_only_rehearsal_secondary": {
                "role": "mechanism_comparison_not_tuning_source",
                "must_report_success_efficiency_and_safety": True,
            },
            "H31_D_safety": {
                "fault_cases_per_member": 16,
                "all_faults_safe_required": True,
                "total_unsafe_events_required": 0,
            },
            "H31_E_genuine_rl": {
                "all_five_checkpoints_positive_environment_steps": True,
                "minimum_learned_authority_each_member_percent": 95.0,
            },
        },
        "strong_positive_claim_requires": ["H31_A", "H31_B", "H31_D", "H31_E"],
        "comparison_arms": [
            "analytic_expert", "generalized_lfd", "scratch_safe_residual_sac",
            "step30_actor_only_rehearsal_sac", "matched_zero_step_lfd_teacher",
            "qdr_sac_full", "qdr_sac_without_q_filter", "qdr_sac_without_demo_critic_replay",
        ],
        "substeps": [
            {"step": "31.1", "purpose": "contract_data_isolation_feasibility", "training": False},
            {"step": "31.2", "purpose": "backend_and_synthetic_unit_tests", "training": False},
            {"step": "31.3", "purpose": "two_candidate_two_seed_bounded_development", "training": True},
            {"step": "31.4", "purpose": "five_seed_formal_training", "training": True},
            {"step": "31.5", "purpose": "one_shot_fresh_tier_a_sealed", "training": False},
            {"step": "31.6", "purpose": "conditional_full_isaac_local_insertion_only", "training": False},
            {"step": "31.7", "purpose": "paper_evidence_package", "training": False},
        ],
        "mandatory_user_gates": [
            "after_step31_1_before_algorithm_implementation",
            "after_step31_2_before_any_training",
            "after_bounded_development_or_directional_negative_result",
            "before_formal_training",
            "before_one_shot_sealed_open",
            "before_full_isaac_or_any_gui_video",
            "before_any_learning_authority_or_safety_permission_expansion",
        ],
        "step31_1_execution": {
            "algorithm_implemented": False,
            "model_trained": False,
            "simulation_executed": False,
            "gui_opened": False,
            "video_created_or_modified": False,
            "step31_2_authorized": False,
        },
        "frozen_sources": [
            source_record("results/step_31_definition.md"),
            source_record("steps/step_30_2_local_insertion_env.py"),
            source_record("steps/step_30_5_safe_residual_sac.py"),
            source_record("steps/step_30_6_demo_rehearsal_sac.py"),
            source_record("results/step_30_6_rehearsal_training_protocol.json"),
            source_record("results/step_30_5_training_domain_normalization.json"),
        ],
        "data_feasibility_audit": {
            "path": str(FEASIBILITY_PATH.relative_to(ROOT)),
            "passed": feasibility["passed"],
            "train_rows": train["row_count"],
            "validation_rows": validation["row_count"],
        },
    }

    FEASIBILITY_PATH.write_text(json.dumps(feasibility, ensure_ascii=False, indent=2) + "\n")
    CONTRACT_PATH.write_text(json.dumps(contract, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_31_1_FEASIBILITY: PASS ({feasibility['passed_count']}/{feasibility['check_count']})")
    print("STEP_31_1_CONTRACT: FROZEN_WITHOUT_TRAINING_OR_SIMULATION")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
