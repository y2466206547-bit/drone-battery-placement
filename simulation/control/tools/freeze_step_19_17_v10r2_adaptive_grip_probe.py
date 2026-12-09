#!/usr/bin/env python3
"""Audit and freeze the Step19.17-v10-R2 paired timing probe."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ISOLATION = RESULTS / "step_19_17_v10r2_isolation_audit.json"
PROTOCOL = RESULTS / "step_19_17_v10r2_adaptive_grip_probe_protocol.json"
AUDIT = RESULTS / "step_19_17_v10r2_adaptive_grip_probe_protocol_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(relative: str) -> dict[str, object]:
    path = ROOT / relative
    return {"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size}


def write_new(path: Path, payload: dict) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite frozen R2 artifact: {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def main() -> int:
    if any(path.exists() for path in (ISOLATION, PROTOCOL, AUDIT)):
        raise FileExistsError("v10-R2 is already frozen")
    harness_path = ROOT / "tools/step_19_17_v10r2_separated_load_transfer.py"
    harness_text = harness_path.read_text()
    harness_tree = ast.parse(harness_text)
    wrappers = [
        ROOT / "steps/step_19_17_v10r2_current_50n_diagnostic.py",
        ROOT / "steps/step_19_17_v10r2_adaptive_bounded_diagnostic.py",
    ]
    wrapper_texts = [path.read_text() for path in wrappers]
    v7_text = (ROOT / "steps/step_19_17_v7_entry_anchor_slow_axial_reliability.py").read_text()
    base_text = (ROOT / "pick_place_ik.py").read_text()
    predecessor = json.loads((RESULTS / "step_19_17_v10r1_integration_analysis.json").read_text())
    control_test = subprocess.run(
        [sys.executable, str(ROOT / "tools/test_step_19_17_v10_adaptive_grip_force_control.py")],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("predecessor_is_unreachable_contract", predecessor["classification"] == "integration_contract_unreachable_not_adaptive_force_effect_test")
    check("pure_control_contract_unchanged", control_test.returncode == 0 and "PASS (13/13)" in control_test.stdout)
    check("frozen_v7_has_200mm_early_transfer", "base.OLD_EXTRACTION_LOAD_TRANSFER_OVERLAP = 0.200" in v7_text)
    check("base_original_transfer_is_15mm", "OLD_EXTRACTION_LOAD_TRANSFER_OVERLAP = 0.015" in base_text)
    check("r2_asserts_200mm_predecessor", "V7_EARLY_LOAD_TRANSFER_OVERLAP_M = 0.200" in harness_text)
    check("r2_sets_shared_15mm_transfer", "R2_LATE_LOAD_TRANSFER_OVERLAP_M = 0.015" in harness_text)
    check("r2_single_runtime_constant_assignment", harness_text.count("OLD_EXTRACTION_LOAD_TRANSFER_OVERLAP =") == 1)
    check("r2_delegates_frozen_v10_diagnostic", "step_19_17_v10_adaptive_grip_diagnostic as diagnostic" in harness_text and "return diagnostic.main()" in harness_text)
    check("both_wrappers_use_same_r2_harness", all("step_19_17_v10r2_separated_load_transfer as r2" in text for text in wrapper_texts))
    check("control_arm_identity", 'r2.main("current_50n", False)' in wrapper_texts[0])
    check("adaptive_arm_identity", 'r2.main("adaptive_bounded", True)' in wrapper_texts[1])
    check("no_force_parameter_in_wrappers", all("FORCE_" not in text and "SLIP_" not in text for text in wrapper_texts))
    check("original_mechanical_bias_not_reassigned", "OLD_GRASP_MECHANICAL_Y_BIAS" not in harness_text and "OLD_GRASP_MECHANICAL_ROLL_BIAS" not in harness_text)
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
        "schema": "step_19_17_v10r2_isolation_audit_v1",
        "date": "2026-08-26",
        "passed": isolation_passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "shared_change": "OLD_EXTRACTION_LOAD_TRANSFER_OVERLAP 0.200 m to 0.015 m in both arms",
        "between_arm_variable": "bounded adaptive guide-supported grip force enabled or disabled",
        "checks": checks,
    })
    if not isolation_passed:
        print(f"STEP_19_17_V10R2_ISOLATION_AUDIT: FAIL ({sum(row['passed'] for row in checks)}/{len(checks)})")
        return 1

    conditions = [
        {"condition_id": "negative_y_r2", "seed": 192270, "values": [0.0, -0.60, 0.07, 0.44, -0.49, 0.07, 0.416, 0.94, 62.0]},
        {"condition_id": "positive_y_r2", "seed": 192271, "values": [0.0, 0.46, -0.05, -0.52, 0.41, -0.08, 0.419, 0.89, 84.0]},
        {"condition_id": "heavy_low_friction_r2", "seed": 192272, "values": [0.0, 0.41, 0.09, 0.57, -0.64, 0.12, 0.420, 0.80, 94.0]},
    ]
    arms = [
        ("current_50n", "steps/step_19_17_v10r2_current_50n_diagnostic.py"),
        ("adaptive_bounded", "steps/step_19_17_v10r2_adaptive_bounded_diagnostic.py"),
    ]
    cases = []
    for condition in conditions:
        values = condition["values"]
        for arm, controller in arms:
            cases.append({
                "case_id": f"step19_17_v10r2_{condition['condition_id']}_{arm}",
                "condition_id": condition["condition_id"],
                "condition_class": "paired_separated_load_transfer_50mm_diagnostic_not_full_task",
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
        "tools/test_step_19_17_v10_adaptive_grip_force_control.py",
        "tools/step_19_17_v10_adaptive_grip_diagnostic.py",
        "tools/step_19_17_v10r2_separated_load_transfer.py",
        "steps/step_19_17_v10r2_current_50n_diagnostic.py",
        "steps/step_19_17_v10r2_adaptive_bounded_diagnostic.py",
        "results/step_19_17_v10r2_adaptive_grip_probe_definition.md",
        "results/step_19_17_v10r2_isolation_audit.json",
        "results/step_19_17_v10_result_manifest_v2.json",
        "results/step_19_17_v10_result_manifest_audit_v2.json",
        "results/step_30_7_corrective_actor_candidates_v1/epochs_20.pt",
        "results/step_28_8_quality_residual_model.json",
    ]
    frozen_sources = [
        "tools/freeze_step_19_17_v10r2_adaptive_grip_probe.py",
        "tools/run_step_19_17_v10r2_adaptive_grip_probe.py",
        "tools/run_step_19_17_v10_adaptive_grip_probe.py",
    ]
    payload = {
        "schema": "step_19_17_v10r2_adaptive_grip_probe_protocol_v1",
        "date": "2026-08-26",
        "status": "frozen_before_fresh_paired_separated_timing_probe",
        "scope": "three fresh matched conditions; shared 15 mm late load transfer; fixed 50 N versus bounded 35-50 N through first 50 mm extraction",
        "condition_generation": {
            "namespace": "192270-192272",
            "prior_seed_overlap_count": 0,
            "selected_before_execution": True,
            "conditions": conditions,
        },
        "arms": [{"grip_arm": arm, "controller": controller} for arm, controller in arms],
        "shared_timing_contract": {
            "close_force_n": 50.0,
            "release_force_n": 50.0,
            "late_load_transfer_overlap_mm": 15.0,
            "late_load_transfer_parent_force_n": 235.0,
            "expected_handoff_within_first_50mm": False,
            "same_in_both_arms": True,
        },
        "frozen_adaptive_contract": {
            "nominal_force_n": 50.0,
            "minimum_force_n": 35.0,
            "force_decrement_n": 5.0,
            "wall_force_enter_n": 2.0,
            "wall_force_sustain_steps": 3,
            "decrement_cooldown_steps": 30,
            "slip_recovery_mm": 1.0,
            "slip_rate_recovery_mm_per_step": 0.08,
            "recovery_latched": True,
        },
        "advancement_gates": {
            "completed_valid_rows": "6_of_6",
            "exact_pairs": "3_of_3",
            "adaptive_safe_50mm": "3_of_3",
            "physical_force_update": "3_of_3",
            "maximum_adaptive_slip_mm": 1.2,
            "maximum_paired_peak_wall_regression_n": 0.25,
            "median_excess_wall_burden_reduction_fraction": 0.05,
            "median_mean_pad_normal_reduction_n": 2.0,
            "no_early_235n_handoff": "6_of_6",
            "fixed_arm_remains_50n": "3_of_3",
            "fixed_arm_mean_pad_normal_below_n": 80.0,
        },
        "hard_safety_threshold_change": False,
        "learning_change": False,
        "mechanical_bias_change": False,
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
            "marker": "results/step_19_17_v10r2_adaptive_grip_probe_execution_marker.json",
            "raw": "results/step_19_17_v10r2_adaptive_grip_probe_raw",
            "matrix": "results/step_19_17_v10r2_adaptive_grip_probe_matrix.json",
        },
        "frozen_inputs": [record(path) for path in frozen_inputs],
        "frozen_sources": [record(path) for path in frozen_sources],
        "next_stop": "Stop at the full-task direction gate even if every short-probe gate passes.",
    }
    write_new(PROTOCOL, payload)
    protocol_checks = [
        ("isolation_audit_passed", isolation_passed),
        ("six_cases", len(cases) == 6),
        ("fresh_seed_namespace", [c["seed"] for c in conditions] == [192270, 192271, 192272]),
        ("three_exact_argument_pairs", all(len({json.dumps(row["arguments"]) for row in cases if row["condition_id"] == c["condition_id"]}) == 1 for c in conditions)),
        ("three_exact_seed_pairs", all(len({row["seed"] for row in cases if row["condition_id"] == c["condition_id"]}) == 1 for c in conditions)),
        ("both_arms_each_condition", all({row["grip_arm"] for row in cases if row["condition_id"] == c["condition_id"]} == {"current_50n", "adaptive_bounded"} for c in conditions)),
        ("shared_15mm_timing", payload["shared_timing_contract"]["late_load_transfer_overlap_mm"] == 15.0),
        ("no_expected_early_handoff", payload["shared_timing_contract"]["expected_handoff_within_first_50mm"] is False),
        ("no_safety_learning_bias_change", not payload["hard_safety_threshold_change"] and not payload["learning_change"] and not payload["mechanical_bias_change"]),
        ("all_frozen_hashes_match", all(sha256(ROOT / row["path"]) == row["sha256"] for row in payload["frozen_inputs"] + payload["frozen_sources"])),
        ("full_task_not_claimed", all(row["condition_class"].endswith("not_full_task") for row in cases)),
        ("next_stop_is_full_task_gate", "Stop at the full-task direction gate" in payload["next_stop"]),
    ]
    protocol_passed = all(ok for _, ok in protocol_checks)
    write_new(AUDIT, {
        "schema": "step_19_17_v10r2_adaptive_grip_probe_protocol_audit_v1",
        "date": "2026-08-26",
        "passed": protocol_passed,
        "passed_count": sum(ok for _, ok in protocol_checks),
        "check_count": len(protocol_checks),
        "protocol_sha256": sha256(PROTOCOL),
        "checks": [{"name": name, "passed": ok} for name, ok in protocol_checks],
    })
    print(f"STEP_19_17_V10R2_ISOLATION_AUDIT: PASS ({sum(row['passed'] for row in checks)}/{len(checks)})")
    print(f"STEP_19_17_V10R2_PROTOCOL_AUDIT: {'PASS' if protocol_passed else 'FAIL'} ({sum(ok for _, ok in protocol_checks)}/{len(protocol_checks)})")
    return 0 if protocol_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

