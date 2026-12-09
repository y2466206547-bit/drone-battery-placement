#!/usr/bin/env python3
"""Audit and freeze the final Step19.17-v10-R4 integration probe."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ISOLATION = RESULTS / "step_19_17_v10r4_adaptive_integration_isolation_audit.json"
PROTOCOL = RESULTS / "step_19_17_v10r4_adaptive_integration_protocol.json"
AUDIT = RESULTS / "step_19_17_v10r4_adaptive_integration_protocol_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(relative: str) -> dict[str, object]:
    path = ROOT / relative
    return {"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size}


def write_new(path: Path, payload: dict) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite frozen R4 artifact: {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def main() -> int:
    if any(path.exists() for path in (ISOLATION, PROTOCOL, AUDIT)):
        raise FileExistsError("v10-R4 is already frozen")
    harness_path = ROOT / "tools/step_19_17_v10r4_post_parent_adaptive_integration.py"
    harness_text = harness_path.read_text()
    harness_tree = ast.parse(harness_text)
    wrapper_text = (ROOT / "steps/step_19_17_v10r4_post_parent_adaptive_integration.py").read_text()
    definition_text = (RESULTS / "step_19_17_v10r4_adaptive_integration_definition.md").read_text()
    r3 = json.loads((RESULTS / "step_19_17_v10r3r2_force_authority_analysis.json").read_text())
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

    check("r3_force_authority_established", r3["causal_interpretation"]["post_parent_force_command_controls_contact_normal"] is True)
    check("r3_fixed_35n_not_robust", r3["causal_interpretation"]["open_loop_35n_is_robust_across_three_conditions"] is False)
    check("pure_supervisor_unchanged_13_of_13", control_test.returncode == 0 and "PASS (13/13)" in control_test.stdout)
    check("delegates_frozen_supervisor", "grip_control.update_adaptive_grip" in harness_text)
    extract_sample_position = harness_text.index("wall_force, slip = self._sample_extract()")
    check("samples_before_parent", extract_sample_position < harness_text.index("ParentController.step(self)", extract_sample_position))
    check("reasserts_after_parent", harness_text.index("ParentController.step(self)", harness_text.index("def step(self)")) < harness_text.index("self._reassert_after_parent(desired_force)"))
    check("every_step_reassertion", "self._reassert_after_parent(desired_force)" in harness_text and "post_parent_updates" in harness_text)
    check("recovery_priority_audited", "post_recovery_non_50_steps" in harness_text and "recovery_latched" in harness_text)
    check("local_pad_axis_audited", "left_rotation[:, 1]" in harness_text and "right_rotation[:, 1]" in harness_text)
    check("drive_force_stiffness_audited", "GetMaxForceAttr" in harness_text and "GetStiffnessAttr" in harness_text)
    check("50mm_sentinel_only", "DIAGNOSTIC_TRAVEL_M = 0.050" in harness_text and "V10R4_DIAGNOSTIC_COMPLETE" in harness_text)
    check("no_full_task_success_claim", "full_task_success_claim=False" in harness_text)
    check("wrapper_only_delegates_r4", "step_19_17_v10r4_post_parent_adaptive_integration as r4" in wrapper_text and "r4.main()" in wrapper_text)
    check("definition_freezes_single_closeout", "final Step19" in definition_text and "No tuning" in definition_text)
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
        "schema": "step_19_17_v10r4_adaptive_integration_isolation_audit_v1",
        "date": "2026-08-26",
        "passed": isolation_passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "only_change": "unchanged v10 supervisor output reasserted after inherited parent on every extraction step",
        "checks": checks,
    })
    if not isolation_passed:
        print(f"STEP_19_17_V10R4_ISOLATION_AUDIT: FAIL ({sum(row['passed'] for row in checks)}/{len(checks)})")
        return 1

    conditions = [
        {"condition_id": "nominal_coverage_r4", "seed": 192289, "values": [0.0, -0.06, 0.01, 0.15, -0.12, 0.02, 0.416, 0.95, 70.0]},
        {"condition_id": "wall_unload_coverage_r4", "seed": 192290, "values": [0.0, 0.36, 0.07, 0.38, -0.42, 0.08, 0.420, 0.84, 88.0]},
        {"condition_id": "slip_recovery_coverage_r4", "seed": 192291, "values": [0.0, 0.15, 0.05, -0.40, 0.35, -0.07, 0.420, 0.78, 98.0]},
    ]
    cases = []
    for condition in conditions:
        values = condition["values"]
        cases.append({
            "case_id": f"step19_17_v10r4_{condition['condition_id']}",
            "condition_id": condition["condition_id"],
            "condition_class": "adaptive_integration_50mm_mechanism_coverage_not_full_task",
            "controller": "steps/step_19_17_v10r4_post_parent_adaptive_integration.py",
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
        "tools/step_19_17_v10_adaptive_grip_force_control.py",
        "tools/test_step_19_17_v10_adaptive_grip_force_control.py",
        "tools/step_19_17_v10_adaptive_grip_diagnostic.py",
        "tools/step_19_17_v10r2_separated_load_transfer.py",
        "tools/step_19_17_v10r4_post_parent_adaptive_integration.py",
        "steps/step_19_17_v10r4_post_parent_adaptive_integration.py",
        "results/step_19_17_v10r4_adaptive_integration_definition.md",
        "results/step_19_17_v10r4_adaptive_integration_isolation_audit.json",
        "results/step_19_17_v10r3_result_manifest.json",
        "results/step_19_17_v10r3_result_manifest_audit.json",
        "results/step_30_7_corrective_actor_candidates_v1/epochs_20.pt",
        "results/step_28_8_quality_residual_model.json",
    ]
    frozen_sources = [
        "tools/freeze_step_19_17_v10r4_adaptive_integration_probe.py",
        "tools/run_step_19_17_v10r4_adaptive_integration_probe.py",
        "tools/run_step_19_17_v10r3r1_force_authority_probe.py",
        "tools/run_step_30_9r2_development_matrix.py",
        "tools/run_step_30_7_development_matrix.py",
        "tools/run_step_27_3_robustness_matrix.py",
    ]
    payload = {
        "schema": "step_19_17_v10r4_adaptive_integration_protocol_v1",
        "date": "2026-08-26",
        "status": "frozen_before_final_fresh_step19_closeout_probe",
        "scope": "three fresh candidate-only 50 mm mechanism-coverage conditions; no performance comparison or full task",
        "condition_generation": {
            "namespace": "192289-192291",
            "prior_seed_overlap_count": 0,
            "selected_before_execution": True,
            "conditions": conditions,
        },
        "adaptive_contract": {
            "nominal_force_n": 50.0,
            "minimum_force_n": 35.0,
            "decrement_force_n": 5.0,
            "wall_enter_n": 2.0,
            "wall_sustain_steps": 3,
            "cooldown_steps": 30,
            "absolute_slip_recovery_mm": 1.0,
            "slip_rate_recovery_mm_per_step": 0.08,
            "recovery_latched_at_50n": True,
            "post_parent_every_step_reassertion": True,
        },
        "closeout_gates": {
            "valid_safe_50mm": "3_of_3",
            "exact_post_parent_drive": "3_of_3",
            "maximum_slip_mm": 1.2,
            "zero_post_recovery_non_50_steps": "3_of_3",
            "local_normal_to_command_ratio": [0.85, 1.05],
            "minimum_samples_for_ratio_gate": 5,
            "real_reduction_coverage": "at_least_1",
            "recovery_latch_coverage": "at_least_1",
            "force_at_or_below_40n_coverage": "at_least_1",
            "no_235n_handoff": "3_of_3",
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
            "gpu_preflight_required": True,
            "completed_case_rerun_forbidden": True,
            "resume_only_absent": True,
        },
        "outputs": {
            "gpu_preflight": "results/step_19_17_v10r4_gpu_preflight.json",
            "marker": "results/step_19_17_v10r4_adaptive_integration_execution_marker.json",
            "raw": "results/step_19_17_v10r4_adaptive_integration_raw",
            "matrix": "results/step_19_17_v10r4_adaptive_integration_matrix.json",
        },
        "frozen_inputs": [record(path) for path in frozen_inputs],
        "frozen_sources": [record(path) for path in frozen_sources],
        "next_stop": "Close Step19 after this matrix regardless of outcome; do not tune, rerun, open a full task, GUI or video automatically.",
    }
    write_new(PROTOCOL, payload)
    protocol_checks = [
        ("isolation_passed", isolation_passed),
        ("three_cases", len(cases) == 3),
        ("fresh_seed_namespace", [row["seed"] for row in cases] == [192289, 192290, 192291]),
        ("no_prior_seed_overlap", not ({row["seed"] for row in cases} & set(range(192260, 192289)))),
        ("candidate_only_not_comparison", len({row["controller"] for row in cases}) == 1),
        ("unchanged_force_contract", payload["adaptive_contract"]["nominal_force_n"] == 50.0 and payload["adaptive_contract"]["minimum_force_n"] == 35.0),
        ("slip_recovery_frozen", payload["adaptive_contract"]["absolute_slip_recovery_mm"] == 1.0 and payload["adaptive_contract"]["recovery_latched_at_50n"] is True),
        ("post_parent_authority_frozen", payload["adaptive_contract"]["post_parent_every_step_reassertion"] is True),
        ("coverage_not_benefit_gates", "performance comparison" in payload["scope"]),
        ("no_safety_learning_mechanical_change", not payload["hard_safety_threshold_change"] and not payload["learning_change"] and not payload["mechanical_bias_change"]),
        ("all_frozen_hashes_match", all(sha256(ROOT / row["path"]) == row["sha256"] for row in payload["frozen_inputs"] + payload["frozen_sources"])),
        ("not_full_task", all(row["condition_class"].endswith("not_full_task") for row in cases)),
        ("completed_rows_immutable", payload["execution"]["completed_case_rerun_forbidden"] is True),
        ("final_step19_stop_frozen", payload["next_stop"].startswith("Close Step19 after this matrix regardless of outcome")),
    ]
    protocol_passed = all(ok for _, ok in protocol_checks)
    write_new(AUDIT, {
        "schema": "step_19_17_v10r4_adaptive_integration_protocol_audit_v1",
        "date": "2026-08-26",
        "passed": protocol_passed,
        "passed_count": sum(ok for _, ok in protocol_checks),
        "check_count": len(protocol_checks),
        "protocol_sha256": sha256(PROTOCOL),
        "checks": [{"name": name, "passed": ok} for name, ok in protocol_checks],
    })
    print(f"STEP_19_17_V10R4_ISOLATION_AUDIT: PASS ({sum(row['passed'] for row in checks)}/{len(checks)})")
    print(f"STEP_19_17_V10R4_PROTOCOL_AUDIT: {'PASS' if protocol_passed else 'FAIL'} ({sum(ok for _, ok in protocol_checks)}/{len(protocol_checks)})")
    return 0 if protocol_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
