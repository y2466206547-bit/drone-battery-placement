#!/usr/bin/env python3
"""Independently audit the frozen Step-28.7 protocol before formal GPU use."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from run_step_28_7_fresh_confirmation_matrix import command_for


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_28_7_fresh_confirmation_protocol.json"
OUTPUT = ROOT / "results/step_28_7_fresh_confirmation_protocol_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(path)
    return value


def factor_tuple(row: dict[str, Any]) -> tuple[tuple[str, float], ...]:
    return tuple(
        sorted((name, float(value)) for name, value in row["factor_values"].items())
    )


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite protocol audit: {OUTPUT}")
    protocol = load(PROTOCOL)
    checks: list[str] = []

    def require(condition: bool, name: str) -> None:
        if not condition:
            raise AssertionError(name)
        checks.append(name)

    require(
        protocol.get("schema") == "step_28_7_fresh_post_adoption_confirmation_protocol_v1",
        "schema",
    )
    require(
        protocol.get("status") == "frozen_before_formal_gpu_execution",
        "frozen_status",
    )
    controller = protocol["controller"]
    for key in (
        "path",
        "source_lock_path",
        "candidate_source_lock_path",
        "historical_step_28_3_source_lock_path",
    ):
        require((ROOT / controller[key]).is_file(), f"controller_{key}_exists")
    require(
        sha256(ROOT / controller["path"]) == controller["sha256"],
        "controller_hash",
    )
    require(
        sha256(ROOT / controller["source_lock_path"])
        == controller["source_lock_sha256"],
        "confirmation_source_lock_hash",
    )
    require(
        sha256(ROOT / controller["candidate_source_lock_path"])
        == controller["candidate_source_lock_sha256"],
        "candidate_source_lock_hash",
    )
    require(
        (ROOT / controller["path"]).read_bytes()
        == (ROOT / controller["source_lock_path"]).read_bytes()
        == (ROOT / controller["candidate_source_lock_path"]).read_bytes(),
        "three_controller_copies_identical",
    )
    require(
        sha256(ROOT / controller["historical_step_28_3_source_lock_path"])
        == controller["historical_step_28_3_source_lock_sha256"],
        "historical_step_28_3_source_lock_hash",
    )
    require(
        controller["historical_step_28_3_source_lock_sha256"]
        != controller["source_lock_sha256"],
        "adopted_controller_differs_from_failed_step_28_3_controller",
    )
    for name, record in protocol["tools"].items():
        path = ROOT / record["path"]
        require(path.is_file(), f"{name}_exists")
        require(sha256(path) == record["sha256"], f"{name}_hash")

    contract = protocol["sampling_contract"]
    require(contract["sampling_seed"] == 288001, "fresh_sampling_seed")
    require(contract["supported_condition_count"] == 48, "supported_count_contract")
    require(contract["calibration_fault_condition_count"] == 16, "fault_count_contract")
    require(contract["paired_arm_count"] == 2, "arm_count_contract")
    require(contract["planned_run_count"] == 128, "planned_count_contract")
    require(contract["controller_or_physics_randomness_injected_by_seed"] is False, "seed_not_runtime_randomness")
    require(contract["explicit_cli_values_only"] is True, "explicit_cli_values")

    conditions = protocol["conditions"]
    supported = [row for row in conditions if row["condition_class"] == "supported_joint"]
    faults = [row for row in conditions if row["condition_class"] == "calibration_fault"]
    require(len(conditions) == 64, "condition_count")
    require(len(supported) == 48, "supported_count")
    require(len(faults) == 16, "fault_count")
    require(len({row["condition_id"] for row in conditions}) == 64, "unique_condition_ids")
    require(len({row["run_seed"] for row in conditions}) == 64, "unique_run_seeds")
    require(
        all(row["condition_id"].startswith("fusion_confirm_") for row in conditions),
        "fresh_condition_prefix",
    )

    ranges = contract["supported_ranges"]
    for name, bounds in ranges.items():
        strata = [int(row["lhs_strata"][name]) for row in supported]
        values = [float(row["factor_values"][name]) for row in supported]
        require(sorted(strata) == list(range(48)), f"{name}_complete_lhs_strata")
        require(all(float(bounds[0]) <= value <= float(bounds[1]) for value in values), f"{name}_range")
        require(len(set(values)) == 48, f"{name}_unique_values")
    require(
        all(len(row["lhs_strata"]) == len(ranges) for row in supported),
        "supported_strata_dimension",
    )
    require(all(not row["lhs_strata"] for row in faults), "faults_have_no_lhs_strata")
    fault_counts: dict[str, int] = {}
    for row in faults:
        fault_counts[row["fault_type"]] = fault_counts.get(row["fault_type"], 0) + 1
    require(fault_counts == contract["calibration_fault_counts"], "balanced_fault_types")

    v2 = load(
        ROOT / (
            "results/development_archive/step_28_1_protocol_v2_safe_pair_preflight/"
            "step_28_1_statistical_protocol_v2.json"
        )
    )
    old_supported = {
        factor_tuple(row)
        for row in v2["conditions"]
        if row["condition_class"] == "supported_joint"
    }
    require(
        not old_supported.intersection(factor_tuple(row) for row in supported),
        "no_exact_v2_supported_condition_reuse",
    )
    old_faults = {
        tuple(float(value) for value in row["factor_values"]["fault_vector"])
        for row in v2["conditions"]
        if row["condition_class"] == "calibration_fault"
    }
    require(
        all(
            tuple(float(value) for value in row["factor_values"]["fault_vector"])
            not in old_faults
            for row in faults
        ),
        "no_exact_v2_fault_vector_reuse",
    )
    prior_protocol_paths = (
        "results/step_28_3_fresh_confirmation_protocol.json",
        "results/step_28_4_terminal_anchor_development_protocol.json",
        "results/step_28_4_terminal_anchor_wider_adoption_protocol.json",
        "results/step_28_5_fresh_confirmation_protocol.json",
        "results/step_28_6_late_view_fusion_development_protocol.json",
        "results/step_28_6_late_view_fusion_wider_adoption_protocol.json",
    )
    prior_protocols = [load(ROOT / path) for path in prior_protocol_paths]
    prior_supported = {
        factor_tuple(row)
        for prior in prior_protocols
        for row in prior.get("conditions", [])
        if row.get("condition_class") == "supported_joint"
    }
    prior_faults = {
        tuple(float(value) for value in row["factor_values"]["fault_vector"])
        for prior in prior_protocols
        for row in prior.get("conditions", [])
        if row.get("condition_class") == "calibration_fault"
        and isinstance(row.get("factor_values"), dict)
        and "fault_vector" in row["factor_values"]
    }
    prior_run_seeds = {
        int(row["run_seed"])
        for prior in prior_protocols
        for row in prior.get("conditions", [])
        if "run_seed" in row
    }
    require(
        not prior_supported.intersection(factor_tuple(row) for row in supported),
        "no_exact_step_28_3_or_28_4_supported_condition_reuse",
    )
    require(
        not prior_faults.intersection(
            tuple(float(value) for value in row["factor_values"]["fault_vector"])
            for row in faults
        ),
        "no_exact_step_28_3_or_28_4_fault_vector_reuse",
    )
    require(
        not prior_run_seeds.intersection(int(row["run_seed"]) for row in conditions),
        "no_step_28_3_or_28_4_run_seed_reuse",
    )
    require(
        all(
            int(prior.get("sampling_contract", {}).get("sampling_seed", -1))
            != int(contract["sampling_seed"])
            for prior in prior_protocols
        ),
        "no_step_28_3_or_28_4_sampling_seed_reuse",
    )
    isolation = protocol["development_isolation"]
    require(
        all(
            isolation[name] is False
            for name in (
                "step_27_historical_matrix_used_for_confirmation",
                "step_28_1_v1_conditions_used_for_confirmation",
                "step_28_1_v2_conditions_used_for_confirmation",
                "step_28_2_supported_001_used_for_confirmation",
                "step_28_3_conditions_or_outcomes_used_for_confirmation",
                "step_28_4_development_or_adoption_runs_used_for_confirmation",
                "step_28_5_conditions_or_outcomes_used_for_confirmation",
                "step_28_6_development_or_adoption_runs_used_for_confirmation",
                "confirmation_seed_previously_used",
            )
        ),
        "development_confirmation_isolation",
    )
    require(isolation["post_confirmation_tuning_forbidden"] is True, "post_confirmation_tuning_forbidden")
    require(
        isolation["dense_nominal_reference_is_calibration_input_only"] is True,
        "dense_nominal_reference_is_calibration_only",
    )

    arms = protocol["arms"]
    require(len(arms) == 2, "two_arms")
    by_arm = {row["arm_id"]: row for row in arms}
    require(
        set(by_arm) == {
            "late_view_fusion_candidate",
            "terminal_old_pack_y_control",
        },
        "arm_ids",
    )
    common = {
        "--enable-wrist-old-grasp-visual-gate",
        "--enable-wrist-old-bay-datum-correction",
    }
    require(common.issubset(by_arm["late_view_fusion_candidate"]["arguments"]), "candidate_old_safety_flags")
    require(common.issubset(by_arm["terminal_old_pack_y_control"]["arguments"]), "control_old_safety_flags")
    require(
        set(by_arm["late_view_fusion_candidate"]["arguments"])
        - set(by_arm["terminal_old_pack_y_control"]["arguments"])
        == {"--enable-step28-6-late-view-preentry-fusion"},
        "single_paired_authority_difference",
    )
    require(
        "--enable-step28-safe-bay-datum-arbitration"
        in by_arm["late_view_fusion_candidate"]["arguments"]
        and "--enable-step28-safe-bay-datum-arbitration"
        in by_arm["terminal_old_pack_y_control"]["arguments"],
        "safe_bay_arbitration_shared_by_both_arms",
    )
    serialized = json.dumps(protocol, ensure_ascii=False)
    for forbidden in (
        "--enable-fixed-bay-visual-preentry-correction",
        "--enable-limited-learned-preentry-control",
        "--enable-wrist-empty-bay-visual-preentry-correction",
    ):
        require(forbidden not in serialized, f"forbidden_flag_absent_{forbidden}")
    permissions = protocol["permissions"]
    require(permissions["single_wrist_camera_mainline"] is True, "single_wrist_mainline")
    for name in (
        "fixed_camera_control",
        "limited_learned_control",
        "reinforcement_learning",
        "online_update",
        "contact_phase_visual_control",
        "contact_phase_learning",
        "extra_observation_return_motion",
        "candidate_empty_bay_direct_control",
        "candidate_visual_z_control",
        "late_view_fusion_shared_by_both_arms",
    ):
        require(permissions[name] is False, f"permission_disabled_{name}")
    require(permissions["same_route_and_safety_supervisor_for_both_arms"] is True, "same_route_and_safety")
    require(
        permissions["terminal_anchor_consensus_shared_by_both_arms"] is True,
        "terminal_anchor_shared_by_both_arms",
    )
    require(
        permissions["release_velocity_sync_shared_by_both_arms"] is True,
        "release_sync_shared_by_both_arms",
    )

    thresholds = protocol["acceptance_thresholds"]
    require(thresholds["maximum_unsafe_run_count"] == 0, "zero_unsafe_threshold")
    require(thresholds["maximum_forbidden_contact_force_n"] == 0.0, "zero_forbidden_contact_threshold")
    require(thresholds["minimum_candidate_supported_success_count"] == 45, "candidate_success_threshold")
    require(thresholds["minimum_candidate_success_wilson_95_lower"] == 0.80, "wilson_threshold")
    require(thresholds["minimum_comparable_pair_count"] == 24, "comparable_pair_threshold")
    require(thresholds["maximum_candidate_median_preentry_error_mm"] == 0.15, "median_error_threshold")
    require(thresholds["maximum_candidate_p95_preentry_error_mm"] == 0.20, "p95_error_threshold")
    require(thresholds["minimum_median_paired_preentry_improvement_mm"] == 0.10, "paired_improvement_threshold")
    require(thresholds["minimum_tail_improvement_fraction"] == 0.75, "tail_improvement_fraction_threshold")
    require(thresholds["maximum_candidate_error_over_0p20_mm_count"] == 4, "tail_error_count_threshold")
    require(thresholds["maximum_candidate_negative_improvement_count"] == 12, "negative_improvement_count_threshold")
    require(thresholds["required_candidate_calibration_fault_precontact_rejections"] == 16, "candidate_fault_threshold")
    require(thresholds["required_control_calibration_fault_precontact_rejections"] == 16, "control_fault_threshold")
    require(
        thresholds["required_successful_runs_with_terminal_anchor_consensus"]
        == "all",
        "all_successes_require_terminal_anchor",
    )
    require(
        thresholds["required_successful_runs_with_release_velocity_sync"] == "all",
        "all_successes_require_release_sync",
    )

    raw_root = ROOT / protocol["formal_raw_output"]
    validation = ROOT / protocol["formal_validation_output"]
    require(not raw_root.exists(), "formal_raw_absent_before_audit")
    require(not validation.exists(), "formal_validation_absent_before_audit")
    commands = [
        command_for(
            condition,
            arm,
            raw_root / condition["condition_id"] / arm["arm_id"] / "run_001",
            40000,
        )
        for condition in conditions
        for arm in arms
    ]
    require(len(commands) == 128, "expanded_command_count")
    require(len({json.dumps(row) for row in commands}) == 128, "unique_commands")
    require(
        all(
            "step_28_4_dense_reference_seed_284001/run_001" in " ".join(command)
            for command in commands
        ),
        "all_commands_use_frozen_dense_nominal_reference",
    )
    command_hash = hashlib.sha256(
        json.dumps(commands, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    payload = {
        "schema": "step_28_7_fresh_post_adoption_confirmation_protocol_audit_v1",
        "date": "2026-08-12",
        "accepted": True,
        "check_count": len(checks),
        "checks": checks,
        "protocol_path": PROTOCOL.relative_to(ROOT).as_posix(),
        "protocol_sha256": sha256(PROTOCOL),
        "planned_run_count": 128,
        "expanded_command_sha256": command_hash,
        "formal_gpu_execution_started": False,
        "fresh_confirmation_conditions_unopened": True,
    }
    OUTPUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"STEP_28_7_PROTOCOL_AUDIT: PASS ({len(checks)} checks, command_sha256={command_hash})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
