#!/usr/bin/env python3
"""Audit and freeze the Step19.17-v10-R3 force-authority probe."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ISOLATION = RESULTS / "step_19_17_v10r3_force_authority_isolation_audit.json"
PROTOCOL = RESULTS / "step_19_17_v10r3_force_authority_protocol.json"
AUDIT = RESULTS / "step_19_17_v10r3_force_authority_protocol_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(relative: str) -> dict[str, object]:
    path = ROOT / relative
    return {"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size}


def write_new(path: Path, payload: dict) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite frozen R3 artifact: {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def main() -> int:
    if any(path.exists() for path in (ISOLATION, PROTOCOL, AUDIT)):
        raise FileExistsError("v10-R3 is already frozen")
    harness_path = ROOT / "tools/step_19_17_v10r3_force_authority_diagnostic.py"
    harness_text = harness_path.read_text()
    harness_tree = ast.parse(harness_text)
    wrapper_text = (ROOT / "steps/step_19_17_v10r3_force_authority_diagnostic.py").read_text()
    definition_text = (RESULTS / "step_19_17_v10r3_force_authority_definition.md").read_text()
    runner_text = (ROOT / "tools/run_step_19_17_v10r3_force_authority_probe.py").read_text()
    r2_matrix = json.loads((RESULTS / "step_19_17_v10r2_adaptive_grip_probe_matrix.json").read_text())
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("r2_is_interpretable_negative", r2_matrix.get("status") == "complete_negative" and r2_matrix.get("interpretable") is True)
    check("r3_delegates_r2_timing", "step_19_17_v10r2_separated_load_transfer as r2" in harness_text)
    check("force_sequence_exact", "FORCE_STAGES_N = (50.0, 45.0, 40.0, 35.0, 50.0)" in harness_text)
    check("plateau_schedule_exact", "STAGE_STEPS = 60" in harness_text and "SETTLE_STEPS = 20" in harness_text)
    check("axial_increment_paused", "base.OLD_EXTRACTION_UP_STEP = 0.0" in harness_text and "entry_control.ACTIVE_AXIAL_STEP_M = 0.0" in harness_text)
    check("axial_constants_restored", "base.OLD_EXTRACTION_UP_STEP = original_axial_step" in harness_text and "entry_control.ACTIVE_AXIAL_STEP_M = original_active_step" in harness_text)
    check("pad_local_y_audited", "left_rotation[:, 1]" in harness_text and "right_rotation[:, 1]" in harness_text)
    check("full_contact_vectors_audited", '"left_force": left_force' in harness_text and '"right_force": right_force' in harness_text)
    check("old_line_projection_retained_only_for_comparison", "line_normal_total_n" in harness_text and "local_normal_total_n" in harness_text)
    check("prismatic_limits_and_coordinates_audited", "GetLowerLimitAttr" in harness_text and "GetUpperLimitAttr" in harness_text and "palm_rotation.T" in harness_text)
    check("drive_target_force_stiffness_audited", "GetTargetPositionAttr" in harness_text and "GetMaxForceAttr" in harness_text and "GetStiffnessAttr" in harness_text)
    check("aperture_slip_travel_audited", '"aperture_m"' in harness_text and '"slip_m"' in harness_text and '"axial_travel_m"' in harness_text)
    check("adaptive_supervisor_disabled", "r2.diagnostic.ADAPTIVE_ENABLED = False" in harness_text)
    check("load_transfer_handoff_fails_closed", "unexpectedly entered the 235 N load-transfer handoff" in harness_text)
    check("wrapper_only_delegates_r3", "step_19_17_v10r3_force_authority_diagnostic as r3" in wrapper_text and "r3.main()" in wrapper_text)
    check("definition_has_pre_registered_gates", "at least 5 N" in definition_text and "1 N" in definition_text and "1.2 mm" in definition_text)
    check("runner_does_not_execute_full_task", "DIAGNOSTIC_COMPLETE" in runner_text and "full_task" not in re.sub(r"full_task_success_claim", "", runner_text))
    check("no_attachment", "FixedJoint" not in harness_text and "attachment=False" in harness_text)
    check("no_learning_change", "learning_change=False" in harness_text)
    safety_assignments = [
        node for node in ast.walk(harness_tree)
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        and any(
            isinstance(target, ast.Name) and "SAFE" in target.id
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        )
    ]
    check("no_hard_safety_assignment", not safety_assignments)
    isolation_passed = all(row["passed"] for row in checks)
    write_new(ISOLATION, {
        "schema": "step_19_17_v10r3_force_authority_isolation_audit_v1",
        "date": "2026-08-26",
        "passed": isolation_passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "intervention": "pause extraction-axis increment and command frozen 50/45/40/35/50 N measurement staircase",
        "observation_correction": "each pad local Y plus prismatic/drive/vector audit; old centre line retained only for comparison",
        "checks": checks,
    })
    if not isolation_passed:
        print(f"STEP_19_17_V10R3_ISOLATION_AUDIT: FAIL ({sum(row['passed'] for row in checks)}/{len(checks)})")
        return 1

    conditions = [
        {"condition_id": "moderate_center_r3", "seed": 192280, "values": [0.0, -0.10, 0.02, 0.18, -0.16, 0.03, 0.416, 0.95, 60.0]},
        {"condition_id": "moderate_neutral_r3", "seed": 192281, "values": [0.0, 0.00, -0.02, -0.20, 0.19, -0.04, 0.418, 0.90, 80.0]},
        {"condition_id": "moderate_positive_r3", "seed": 192282, "values": [0.0, 0.10, 0.04, 0.24, -0.21, 0.05, 0.420, 0.80, 95.0]},
    ]
    cases = []
    for condition in conditions:
        values = condition["values"]
        cases.append({
            "case_id": f"step19_17_v10r3_{condition['condition_id']}",
            "condition_id": condition["condition_id"],
            "condition_class": "force_authority_measurement_only_not_full_task",
            "controller": "steps/step_19_17_v10r3_force_authority_diagnostic.py",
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
        })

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
        "tools/step_19_17_v10_adaptive_grip_diagnostic.py",
        "tools/step_19_17_v10r2_separated_load_transfer.py",
        "tools/step_19_17_v10r3_force_authority_diagnostic.py",
        "steps/step_19_17_v10r3_force_authority_diagnostic.py",
        "results/step_19_17_v10r3_force_authority_definition.md",
        "results/step_19_17_v10r3_force_authority_isolation_audit.json",
        "results/step_19_17_v10r2_result_manifest.json",
        "results/step_19_17_v10r2_result_manifest_audit.json",
        "results/step_30_7_corrective_actor_candidates_v1/epochs_20.pt",
        "results/step_28_8_quality_residual_model.json",
    ]
    frozen_sources = [
        "tools/freeze_step_19_17_v10r3_force_authority_probe.py",
        "tools/run_step_19_17_v10r3_force_authority_probe.py",
    ]
    payload = {
        "schema": "step_19_17_v10r3_force_authority_protocol_v1",
        "date": "2026-08-26",
        "status": "frozen_before_fresh_measurement_probe",
        "scope": "three fresh moderate guide-supported conditions; axial hold; 50/45/40/35/50 N local-pad force-authority measurement",
        "condition_generation": {
            "namespace": "192280-192282",
            "prior_seed_overlap_count": 0,
            "selected_before_execution": True,
            "conditions": conditions,
        },
        "measurement_contract": {
            "force_sequence_n": [50.0, 45.0, 40.0, 35.0, 50.0],
            "stage_steps": 60,
            "settle_steps": 20,
            "sample_steps": 40,
            "axial_command_step_mm": 0.0,
            "pad_normal_axis": "each_finger_local_y_from_world_orientation",
            "old_center_line_role": "comparison_only",
            "late_load_transfer_overlap_mm": 15.0,
            "load_transfer_handoff_permitted": False,
        },
        "measurement_gates": {
            "completed_valid_rows": "3_of_3",
            "five_plateaus": "3_of_3",
            "exact_drive_readback": "3_of_3",
            "maximum_unintended_axial_travel_mm": 2.0,
            "maximum_grasp_slip_mm": 1.2,
            "no_235n_load_transfer_handoff": "3_of_3",
            "six_forbidden_contacts_zero": "3_of_3",
        },
        "force_authority_gates": {
            "descending_local_normal_response": "non_increasing_with_1n_tolerance_3_of_3",
            "initial_50n_minus_35n_minimum_n": 5.0,
            "recovery_50n_minus_35n_minimum_n": 5.0,
        },
        "hard_safety_threshold_change": False,
        "learning_change": False,
        "mechanical_bias_change": False,
        "planned_run_count": 3,
        "cases": cases,
        "execution": {
            "headless": True,
            "max_steps": 15000,
            "timeout_s": 240,
            "completed_case_rerun_forbidden": True,
            "resume_only_absent": True,
        },
        "outputs": {
            "marker": "results/step_19_17_v10r3_force_authority_execution_marker.json",
            "raw": "results/step_19_17_v10r3_force_authority_raw",
            "matrix": "results/step_19_17_v10r3_force_authority_matrix.json",
        },
        "frozen_inputs": [record(path) for path in frozen_inputs],
        "frozen_sources": [record(path) for path in frozen_sources],
        "next_stop": "Stop at the Step19 physical-model direction gate after interpreting the three measurements; do not open a full-task run or tune automatically.",
    }
    write_new(PROTOCOL, payload)
    protocol_checks = [
        ("isolation_audit_passed", isolation_passed),
        ("three_cases", len(cases) == 3),
        ("fresh_seed_namespace", [row["seed"] for row in cases] == [192280, 192281, 192282]),
        ("one_measurement_arm_only", len({row["controller"] for row in cases}) == 1),
        ("five_force_stages", payload["measurement_contract"]["force_sequence_n"] == [50.0, 45.0, 40.0, 35.0, 50.0]),
        ("forty_samples_per_plateau", payload["measurement_contract"]["sample_steps"] == 40),
        ("zero_axial_command", payload["measurement_contract"]["axial_command_step_mm"] == 0.0),
        ("local_pad_axis_primary", payload["measurement_contract"]["pad_normal_axis"].startswith("each_finger_local_y")),
        ("old_line_comparison_only", payload["measurement_contract"]["old_center_line_role"] == "comparison_only"),
        ("handoff_not_permitted", payload["measurement_contract"]["load_transfer_handoff_permitted"] is False),
        ("no_safety_learning_bias_change", not payload["hard_safety_threshold_change"] and not payload["learning_change"] and not payload["mechanical_bias_change"]),
        ("all_frozen_hashes_match", all(sha256(ROOT / row["path"]) == row["sha256"] for row in payload["frozen_inputs"] + payload["frozen_sources"])),
        ("not_full_task", all(row["condition_class"].endswith("not_full_task") for row in cases)),
        ("stop_gate_frozen", payload["next_stop"].startswith("Stop at the Step19 physical-model direction gate")),
    ]
    protocol_passed = all(ok for _, ok in protocol_checks)
    write_new(AUDIT, {
        "schema": "step_19_17_v10r3_force_authority_protocol_audit_v1",
        "date": "2026-08-26",
        "passed": protocol_passed,
        "passed_count": sum(ok for _, ok in protocol_checks),
        "check_count": len(protocol_checks),
        "protocol_sha256": sha256(PROTOCOL),
        "checks": [{"name": name, "passed": ok} for name, ok in protocol_checks],
    })
    print(f"STEP_19_17_V10R3_ISOLATION_AUDIT: PASS ({sum(row['passed'] for row in checks)}/{len(checks)})")
    print(f"STEP_19_17_V10R3_PROTOCOL_AUDIT: {'PASS' if protocol_passed else 'FAIL'} ({sum(ok for _, ok in protocol_checks)}/{len(protocol_checks)})")
    return 0 if protocol_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
