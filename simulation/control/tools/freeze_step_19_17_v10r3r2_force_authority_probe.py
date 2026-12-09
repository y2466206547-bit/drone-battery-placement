#!/usr/bin/env python3
"""Freeze R3-R2 post-parent ordering and three fresh force-authority cases."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ISOLATION = RESULTS / "step_19_17_v10r3r2_force_authority_isolation_audit.json"
PROTOCOL = RESULTS / "step_19_17_v10r3r2_force_authority_protocol.json"
AUDIT = RESULTS / "step_19_17_v10r3r2_force_authority_protocol_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(relative: str) -> dict[str, object]:
    path = ROOT / relative
    return {"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size}


def write_new(path: Path, payload: dict) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite frozen R3-R2 artifact: {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def main() -> int:
    if any(path.exists() for path in (ISOLATION, PROTOCOL, AUDIT)):
        raise FileExistsError("v10-R3-R2 is already frozen")
    harness_path = ROOT / "tools/step_19_17_v10r3r2_post_parent_force_authority.py"
    harness_text = harness_path.read_text()
    harness_tree = ast.parse(harness_text)
    wrapper_text = (ROOT / "steps/step_19_17_v10r3r2_post_parent_force_authority.py").read_text()
    integration = json.loads((RESULTS / "step_19_17_v10r3r1_integration_analysis.json").read_text())
    r3_protocol = json.loads((RESULTS / "step_19_17_v10r3_force_authority_protocol.json").read_text())
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("predecessor_force_contract_overwritten", integration["classification"] == "measurement_sequence_safe_but_staged_force_contract_overwritten_before_physics")
    check("predecessor_physical_response_not_claimed", integration["physical_force_response_conclusion_permitted"] is False)
    check("inherits_frozen_r3_measurement", "Step1917V10R3ForceAuthorityDiagnosticController" in harness_text)
    check("calls_parent_before_reassertion", harness_text.index("ParentController.step(self)", harness_text.index("def step(self)")) < harness_text.index("self._reassert_stage_after_parent", harness_text.index("def step(self)")))
    check("reasserts_every_extract_controller_step", "self._reassert_stage_after_parent(report=self.step19_17_v10r3_stage_step == 0)" in harness_text)
    check("new_stage_reasserted_without_stale_frame", "self._reassert_stage_after_parent(report=True)" in harness_text)
    check("force_values_delegated_not_redefined", "FORCE_STAGES_N =" not in harness_text and "r3.FORCE_STAGES_N" in harness_text)
    check("measurement_schedule_delegated_not_redefined", "STAGE_STEPS =" not in harness_text and "r3.STAGE_STEPS" in harness_text and "r3.SETTLE_STEPS" in harness_text)
    check("axial_pause_retained", "base.OLD_EXTRACTION_UP_STEP = 0.0" in harness_text and "entry_control.ACTIVE_AXIAL_STEP_M = 0.0" in harness_text)
    check("axial_constants_restored", "base.OLD_EXTRACTION_UP_STEP = original_axial_step" in harness_text and "entry_control.ACTIVE_AXIAL_STEP_M = original_active_step" in harness_text)
    check("drive_readback_retained", "GetMaxForceAttr" in harness_text and "GetStiffnessAttr" in harness_text and "readback_exact" in harness_text)
    check("wrapper_only_delegates_r3r2", "step_19_17_v10r3r2_post_parent_force_authority as r3r2" in wrapper_text and "r3r2.main()" in wrapper_text)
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
        "schema": "step_19_17_v10r3r2_force_authority_isolation_audit_v1",
        "date": "2026-08-26",
        "passed": isolation_passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "only_change": "reassert unchanged R3 stage force after inherited Step19.16 parent on every extract controller step",
        "checks": checks,
    })
    if not isolation_passed:
        print(f"STEP_19_17_V10R3R2_ISOLATION_AUDIT: FAIL ({sum(row['passed'] for row in checks)}/{len(checks)})")
        return 1

    conditions = [
        {"condition_id": "moderate_center_r3r2", "seed": 192286, "values": [0.0, -0.11, 0.02, 0.16, -0.13, 0.02, 0.416, 0.94, 68.0]},
        {"condition_id": "moderate_neutral_r3r2", "seed": 192287, "values": [0.0, 0.01, -0.02, -0.17, 0.15, -0.02, 0.418, 0.89, 84.0]},
        {"condition_id": "moderate_positive_r3r2", "seed": 192288, "values": [0.0, 0.11, 0.04, 0.21, -0.18, 0.04, 0.420, 0.81, 90.0]},
    ]
    cases = []
    for condition in conditions:
        values = condition["values"]
        cases.append({
            "case_id": f"step19_17_v10r3r2_{condition['condition_id']}",
            "condition_id": condition["condition_id"],
            "condition_class": "force_authority_measurement_only_not_full_task",
            "controller": "steps/step_19_17_v10r3r2_post_parent_force_authority.py",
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

    frozen_inputs = [row["path"] for row in r3_protocol["frozen_inputs"]] + [
        "results/step_19_17_v10r3_force_authority_protocol.json",
        "results/step_19_17_v10r3_force_authority_protocol_audit.json",
        "results/step_19_17_v10r3r1_force_authority_protocol.json",
        "results/step_19_17_v10r3r1_force_authority_protocol_audit.json",
        "results/step_19_17_v10r3r1_force_authority_matrix.json",
        "results/step_19_17_v10r3r1_integration_analysis.json",
        "tools/step_19_17_v10r3r2_post_parent_force_authority.py",
        "steps/step_19_17_v10r3r2_post_parent_force_authority.py",
        "results/step_19_17_v10r3r2_force_authority_isolation_audit.json",
    ]
    frozen_sources = [
        "tools/run_step_19_17_v10r3_force_authority_probe.py",
        "tools/run_step_19_17_v10r3r1_force_authority_probe.py",
        "tools/run_step_19_17_v10r3r2_force_authority_probe.py",
        "tools/freeze_step_19_17_v10r3r2_force_authority_probe.py",
    ]
    payload = {
        "schema": "step_19_17_v10r3r2_force_authority_protocol_v1",
        "date": "2026-08-26",
        "status": "frozen_before_fresh_post_parent_force_authority_probe",
        "predecessor_classification": integration["classification"],
        "prior_completed_rows_rerun": False,
        "only_change": "post_parent_every_step_force_reassertion",
        "measurement_contract": r3_protocol["measurement_contract"],
        "measurement_gates": r3_protocol["measurement_gates"],
        "force_authority_gates": r3_protocol["force_authority_gates"],
        "condition_generation": {
            "namespace": "192286-192288",
            "prior_seed_overlap_count": 0,
            "selected_before_execution": True,
            "conditions": conditions,
        },
        "environment_contract": {
            "nvidia_smi_preflight_required": True,
            "gpu_visible_required_before_marker": True,
            "isaac_execution_requires_gpu_access": True,
        },
        "hard_safety_threshold_change": False,
        "learning_change": False,
        "mechanical_bias_change": False,
        "measurement_implementation_change": False,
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
            "gpu_preflight": "results/step_19_17_v10r3r2_gpu_preflight.json",
            "marker": "results/step_19_17_v10r3r2_force_authority_execution_marker.json",
            "raw": "results/step_19_17_v10r3r2_force_authority_raw",
            "matrix": "results/step_19_17_v10r3r2_force_authority_matrix.json",
        },
        "frozen_inputs": [record(path) for path in dict.fromkeys(frozen_inputs)],
        "frozen_sources": [record(path) for path in frozen_sources],
        "next_stop": "Stop at the Step19 physical-model direction gate after interpreting R3-R2; no tuning or full-task run is automatic.",
    }
    write_new(PROTOCOL, payload)
    protocol_checks = [
        ("isolation_passed", isolation_passed),
        ("only_ordering_changed", payload["only_change"] == "post_parent_every_step_force_reassertion"),
        ("measurement_contract_identical", payload["measurement_contract"] == r3_protocol["measurement_contract"]),
        ("measurement_gates_identical", payload["measurement_gates"] == r3_protocol["measurement_gates"]),
        ("force_gates_identical", payload["force_authority_gates"] == r3_protocol["force_authority_gates"]),
        ("three_fresh_seeds", [row["seed"] for row in cases] == [192286, 192287, 192288]),
        ("fresh_seed_no_prior_overlap", not ({row["seed"] for row in cases} & set(range(192280, 192286)))),
        ("prior_rows_not_rerun", payload["prior_completed_rows_rerun"] is False),
        ("gpu_preflight_required", payload["environment_contract"]["nvidia_smi_preflight_required"] is True),
        ("no_safety_learning_mechanical_change", not payload["hard_safety_threshold_change"] and not payload["learning_change"] and not payload["mechanical_bias_change"]),
        ("all_frozen_hashes_match", all(sha256(ROOT / row["path"]) == row["sha256"] for row in payload["frozen_inputs"] + payload["frozen_sources"])),
        ("not_full_task", all(row["condition_class"].endswith("not_full_task") for row in cases)),
        ("completed_rows_immutable", payload["execution"]["completed_case_rerun_forbidden"] is True),
        ("stop_gate_frozen", payload["next_stop"].startswith("Stop at the Step19 physical-model direction gate")),
    ]
    protocol_passed = all(ok for _, ok in protocol_checks)
    write_new(AUDIT, {
        "schema": "step_19_17_v10r3r2_force_authority_protocol_audit_v1",
        "date": "2026-08-26",
        "passed": protocol_passed,
        "passed_count": sum(ok for _, ok in protocol_checks),
        "check_count": len(protocol_checks),
        "protocol_sha256": sha256(PROTOCOL),
        "checks": [{"name": name, "passed": ok} for name, ok in protocol_checks],
    })
    print(f"STEP_19_17_V10R3R2_ISOLATION_AUDIT: PASS ({sum(row['passed'] for row in checks)}/{len(checks)})")
    print(f"STEP_19_17_V10R3R2_PROTOCOL_AUDIT: {'PASS' if protocol_passed else 'FAIL'} ({sum(ok for _, ok in protocol_checks)}/{len(protocol_checks)})")
    return 0 if protocol_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
