#!/usr/bin/env python3
"""Audit and freeze the one-shot Step19.17-v10 mechanism probe."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CONTROL_AUDIT = RESULTS / "step_19_17_v10_adaptive_grip_contract_audit.json"
PROTOCOL = RESULTS / "step_19_17_v10_adaptive_grip_probe_protocol.json"
PROTOCOL_AUDIT = RESULTS / "step_19_17_v10_adaptive_grip_probe_protocol_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hash_row(relative: str) -> dict[str, object]:
    path = ROOT / relative
    return {"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size}


def write_new(path: Path, payload: dict) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite frozen artifact: {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def case(condition: dict, arm: str, controller: str) -> dict[str, object]:
    values = condition["values"]
    return {
        "case_id": f"step19_17_v10_{condition['condition_id']}_{arm}",
        "condition_id": condition["condition_id"],
        "condition_class": "paired_adaptive_grip_50mm_diagnostic_not_full_task",
        "grip_arm": arm,
        "controller": controller,
        "visual_method": "parent_preserving_r2",
        "arm": "analytic",
        "seed": condition["seed"],
        "fault": "none",
        "arguments": [
            "--bay-body-translation-error-mm", values[0], values[1], values[2],
            "--new-battery-xy-mm", values[3], values[4],
            "--new-battery-yaw-deg", values[5],
            "--battery-mass", values[6],
            "--friction-scale", values[7],
            "--wrist-observation-delay-ms", values[8],
        ],
    }


def main() -> int:
    for output in (CONTROL_AUDIT, PROTOCOL, PROTOCOL_AUDIT):
        if output.exists():
            raise FileExistsError(f"v10 probe is already frozen: {output}")
    control_path = ROOT / "tools/step_19_17_v10_adaptive_grip_force_control.py"
    diagnostic_path = ROOT / "tools/step_19_17_v10_adaptive_grip_diagnostic.py"
    base_path = ROOT / "pick_place_ik.py"
    control_text = control_path.read_text()
    diagnostic_text = diagnostic_path.read_text()
    base_text = base_path.read_text()
    diagnostic_tree = ast.parse(diagnostic_text)
    test = subprocess.run(
        [sys.executable, str(ROOT / "tools/test_step_19_17_v10_adaptive_grip_force_control.py")],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("pure_control_tests_13_of_13", test.returncode == 0 and "PASS (13/13)" in test.stdout)
    check("nominal_force_50n", "NOMINAL_FORCE_N = 50.0" in control_text)
    check("minimum_force_35n", "MINIMUM_FORCE_N = 35.0" in control_text)
    check("decrement_5n", "FORCE_DECREMENT_N = 5.0" in control_text)
    check("wall_entry_2n", "WALL_FORCE_ENTER_N = 2.0" in control_text)
    check("three_step_wall_sustain", "WALL_FORCE_SUSTAIN_STEPS = 3" in control_text)
    check("thirty_step_cooldown", "DECREMENT_COOLDOWN_STEPS = 30" in control_text)
    check("slip_recovery_1mm", "SLIP_RECOVERY_M = 0.0010" in control_text)
    check("slip_rate_recovery_0_08mm", "SLIP_RATE_RECOVERY_M_PER_STEP = 0.00008" in control_text)
    check("recovery_is_permanently_latched", "recovery_latched=True" in control_text)
    check("physical_force_command", "self.gripper.command_close(force=decision.state.force_n)" in diagnostic_text)
    check("both_max_force_attrs_read_back", diagnostic_text.count("GetMaxForceAttr().Get()") == 2)
    check("both_stiffness_attrs_read_back", diagnostic_text.count("GetStiffnessAttr().Get()") == 2)
    check("base_force_changes_max_force", "GetMaxForceAttr().Set(per_pad_force_limit)" in base_text)
    check("base_force_changes_stiffness", "GetStiffnessAttr().Set(pad_stiffness)" in base_text)
    check("base_splits_total_force_between_pads", "per_pad_force_limit = 0.5 * force" in base_text)
    check("adaptive_only_in_extract_old", 'if state_before == "extract_old":' in diagnostic_text)
    check("load_transfer_not_overridden", "not self.old_extraction_load_transfer_executed" in diagnostic_text and "adaptive_override_after_handoff=False" in diagnostic_text)
    check("diagnostic_stop_50mm", "DIAGNOSTIC_TRAVEL_M = 0.050" in diagnostic_text)
    check("no_full_task_success_claim", "full_task_success_claim=False" in diagnostic_text)
    check("no_attachment", "FixedJoint" not in diagnostic_text and "attachment=False" in diagnostic_text)
    check("no_learning_change", "learning_change=False" in diagnostic_text)
    safety_assignments = [
        node for node in ast.walk(diagnostic_tree)
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        and any(
            isinstance(target, ast.Name) and "SAFE" in target.id
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        )
    ]
    check("no_hard_safety_assignment", not safety_assignments)
    check("inherits_frozen_v7", "step_19_17_v7_entry_anchor_slow_axial_reliability as v7" in diagnostic_text)
    check("original_y_roll_not_reassigned", "OLD_GRASP_MECHANICAL_Y_BIAS" not in diagnostic_text and "OLD_GRASP_MECHANICAL_ROLL_BIAS" not in diagnostic_text)
    contract_passed = all(row["passed"] for row in checks)
    write_new(CONTROL_AUDIT, {
        "schema": "step_19_17_v10_adaptive_grip_contract_audit_v1",
        "date": "2026-08-26",
        "passed": contract_passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "test_output": test.stdout.splitlines(),
        "checks": checks,
    })
    if not contract_passed:
        print(f"STEP_19_17_V10_CONTRACT_AUDIT: FAIL ({sum(row['passed'] for row in checks)}/{len(checks)})")
        return 1

    conditions = [
        {"condition_id": "negative_y_fresh", "seed": 192250, "values": [0.0, -0.54, 0.08, 0.42, -0.55, 0.08, 0.414, 0.96, 55.0]},
        {"condition_id": "positive_y_fresh", "seed": 192251, "values": [0.0, 0.52, -0.06, -0.48, 0.44, -0.10, 0.417, 0.91, 75.0]},
        {"condition_id": "heavy_low_friction_fresh", "seed": 192252, "values": [0.0, 0.35, 0.12, 0.62, -0.58, 0.16, 0.420, 0.80, 90.0]},
    ]
    arms = [
        ("current_50n", "steps/step_19_17_v10_current_50n_diagnostic.py"),
        ("adaptive_bounded", "steps/step_19_17_v10_adaptive_bounded_diagnostic.py"),
    ]
    cases = [case(condition, arm, controller) for condition in conditions for arm, controller in arms]
    frozen_inputs = [
        "pick_place_ik.py",
        "steps/step_19_16_visible_physical_friction_grasp.py",
        "steps/step_19_17_v7_entry_anchor_slow_axial_reliability.py",
        "tools/step_19_17_v7_entry_anchor_control.py",
        "tools/step_30_9r2_parent_preserving_fallback.py",
        "tools/run_step_30_9r2_development_matrix.py",
        "tools/run_step_30_7_development_matrix.py",
        "tools/run_step_27_3_robustness_matrix.py",
        "tools/step_19_17_v10_adaptive_grip_force_control.py",
        "tools/test_step_19_17_v10_adaptive_grip_force_control.py",
        "tools/step_19_17_v10_adaptive_grip_diagnostic.py",
        "steps/step_19_17_v10_current_50n_diagnostic.py",
        "steps/step_19_17_v10_adaptive_bounded_diagnostic.py",
        "results/step_19_17_v10_adaptive_grip_probe_definition.md",
        "results/step_19_17_v10_adaptive_grip_contract_audit.json",
        "results/step_30_7_corrective_actor_candidates_v1/epochs_20.pt",
        "results/step_28_8_quality_residual_model.json",
    ]
    frozen_sources = [
        "tools/freeze_step_19_17_v10_adaptive_grip_probe.py",
        "tools/run_step_19_17_v10_adaptive_grip_probe.py",
    ]
    payload = {
        "schema": "step_19_17_v10_adaptive_grip_probe_protocol_v1",
        "date": "2026-08-26",
        "status": "frozen_before_paired_short_probe",
        "scope": "three fresh matched conditions by frozen 50 N and bounded adaptive grip; physical close plus first 50 mm extraction only",
        "research_variable": "post_unlock_extract_old_total_grip_force_policy_only",
        "condition_generation": {
            "namespace": "192250-192252",
            "prior_seed_overlap_count": 0,
            "selected_before_execution": True,
            "conditions": conditions,
        },
        "arms": [
            {"grip_arm": arm, "controller": controller}
            for arm, controller in arms
        ],
        "frozen_contract": {
            "nominal_force_n": 50.0,
            "minimum_force_n": 35.0,
            "force_decrement_n": 5.0,
            "wall_force_enter_n": 2.0,
            "wall_force_sustain_steps": 3,
            "decrement_cooldown_steps": 30,
            "slip_recovery_mm": 1.0,
            "slip_rate_recovery_mm_per_step": 0.08,
            "recovery_latched": True,
            "diagnostic_travel_mm": 50.0,
            "original_mechanical_y_bias_mm": -3.0,
            "original_mechanical_roll_bias_deg": -0.45,
            "close_and_release_force_unchanged": True,
            "hard_safety_threshold_change": False,
            "learning_change": False,
            "attachment": False,
        },
        "advancement_gates": {
            "completed_valid_rows": "6_of_6",
            "exact_pairs": "3_of_3",
            "adaptive_safe_50mm": "3_of_3",
            "physical_force_update": "3_of_3",
            "maximum_adaptive_slip_mm": 1.2,
            "maximum_paired_peak_wall_regression_n": 0.25,
            "median_excess_wall_impulse_reduction_fraction": 0.05,
            "median_mean_pad_normal_reduction_n": 2.0,
        },
        "planned_run_count": 6,
        "cases": cases,
        "execution": {
            "headless": True,
            "max_steps": 15000,
            "timeout_s": 240,
            "completed_case_rerun_forbidden": True,
            "resume_only_absent": True,
        },
        "outputs": {
            "marker": "results/step_19_17_v10_adaptive_grip_probe_execution_marker.json",
            "raw": "results/step_19_17_v10_adaptive_grip_probe_raw",
            "matrix": "results/step_19_17_v10_adaptive_grip_probe_matrix.json",
        },
        "frozen_inputs": [hash_row(path) for path in frozen_inputs],
        "frozen_sources": [hash_row(path) for path in frozen_sources],
        "next_stop": "full-task candidate protocol may be frozen only if every advancement gate passes",
    }
    write_new(PROTOCOL, payload)

    protocol_checks = [
        ("contract_audit_passed", contract_passed),
        ("six_cases", len(cases) == 6),
        ("three_exact_pairs", all(sum(row["condition_id"] == c["condition_id"] for row in cases) == 2 for c in conditions)),
        ("fresh_seed_namespace", [c["seed"] for c in conditions] == [192250, 192251, 192252]),
        ("both_arms_each_condition", all({row["grip_arm"] for row in cases if row["condition_id"] == c["condition_id"]} == {"current_50n", "adaptive_bounded"} for c in conditions)),
        ("matched_pair_arguments", all(len({json.dumps(row["arguments"]) for row in cases if row["condition_id"] == c["condition_id"]}) == 1 for c in conditions)),
        ("matched_pair_seed", all(len({row["seed"] for row in cases if row["condition_id"] == c["condition_id"]}) == 1 for c in conditions)),
        ("frozen_files_exist", all((ROOT / row["path"]).is_file() for row in payload["frozen_inputs"] + payload["frozen_sources"])),
        ("all_frozen_hashes_match", all(sha256(ROOT / row["path"]) == row["sha256"] for row in payload["frozen_inputs"] + payload["frozen_sources"])),
        ("no_full_task_claim", all(row["condition_class"].endswith("not_full_task") for row in cases)),
        ("safety_threshold_unchanged", payload["frozen_contract"]["hard_safety_threshold_change"] is False),
        ("learning_unchanged", payload["frozen_contract"]["learning_change"] is False),
        ("no_attachment", payload["frozen_contract"]["attachment"] is False),
    ]
    protocol_passed = all(ok for _, ok in protocol_checks)
    write_new(PROTOCOL_AUDIT, {
        "schema": "step_19_17_v10_adaptive_grip_probe_protocol_audit_v1",
        "date": "2026-08-26",
        "passed": protocol_passed,
        "passed_count": sum(ok for _, ok in protocol_checks),
        "check_count": len(protocol_checks),
        "protocol_sha256": sha256(PROTOCOL),
        "checks": [{"name": name, "passed": ok} for name, ok in protocol_checks],
    })
    print(f"STEP_19_17_V10_CONTRACT_AUDIT: PASS ({sum(row['passed'] for row in checks)}/{len(checks)})")
    print(f"STEP_19_17_V10_PROTOCOL_AUDIT: {'PASS' if protocol_passed else 'FAIL'} ({sum(ok for _, ok in protocol_checks)}/{len(protocol_checks)})")
    return 0 if protocol_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

