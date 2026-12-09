#!/usr/bin/env python3
"""Freeze fresh R3-R1 cases after the R3 sandbox/GPU invalidation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PROTOCOL = RESULTS / "step_19_17_v10r3r1_force_authority_protocol.json"
AUDIT = RESULTS / "step_19_17_v10r3r1_force_authority_protocol_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(relative: str) -> dict[str, object]:
    path = ROOT / relative
    return {"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size}


def write_new(path: Path, payload: dict) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite frozen R3-R1 artifact: {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def main() -> int:
    if PROTOCOL.exists() or AUDIT.exists():
        raise FileExistsError("v10-R3-R1 is already frozen")
    invalid = json.loads((RESULTS / "step_19_17_v10r3_infrastructure_analysis.json").read_text())
    r3_protocol = json.loads((RESULTS / "step_19_17_v10r3_force_authority_protocol.json").read_text())
    conditions = [
        {"condition_id": "moderate_center_r3r1", "seed": 192283, "values": [0.0, -0.12, 0.03, 0.17, -0.14, 0.02, 0.416, 0.95, 65.0]},
        {"condition_id": "moderate_neutral_r3r1", "seed": 192284, "values": [0.0, 0.02, -0.01, -0.18, 0.16, -0.03, 0.418, 0.90, 82.0]},
        {"condition_id": "moderate_positive_r3r1", "seed": 192285, "values": [0.0, 0.12, 0.03, 0.22, -0.19, 0.04, 0.420, 0.82, 92.0]},
    ]
    cases = []
    for condition in conditions:
        values = condition["values"]
        cases.append({
            "case_id": f"step19_17_v10r3r1_{condition['condition_id']}",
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
        row["path"] for row in r3_protocol["frozen_inputs"]
        if row["path"] not in {
            "results/step_19_17_v10r3_force_authority_isolation_audit.json"
        }
    ] + [
        "results/step_19_17_v10r3_force_authority_isolation_audit.json",
        "results/step_19_17_v10r3_force_authority_protocol.json",
        "results/step_19_17_v10r3_force_authority_protocol_audit.json",
        "results/step_19_17_v10r3_force_authority_matrix.json",
        "results/step_19_17_v10r3_infrastructure_analysis.json",
    ]
    frozen_sources = [
        "tools/run_step_19_17_v10r3_force_authority_probe.py",
        "tools/run_step_19_17_v10r3r1_force_authority_probe.py",
        "tools/freeze_step_19_17_v10r3r1_force_authority_probe.py",
    ]
    payload = {
        "schema": "step_19_17_v10r3r1_force_authority_protocol_v1",
        "date": "2026-08-26",
        "status": "frozen_after_r3_infrastructure_invalidation_before_fresh_gpu_visible_probe",
        "predecessor_classification": invalid["classification"],
        "completed_r3_rows_rerun": False,
        "measurement_contract": r3_protocol["measurement_contract"],
        "measurement_gates": r3_protocol["measurement_gates"],
        "force_authority_gates": r3_protocol["force_authority_gates"],
        "condition_generation": {
            "namespace": "192283-192285",
            "prior_seed_overlap_count": 0,
            "selected_before_execution": True,
            "conditions": conditions,
        },
        "environment_contract": {
            "nvidia_smi_preflight_required": True,
            "gpu_visible_required_before_marker": True,
            "preflight_is_experiment_measurement": False,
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
            "gpu_preflight": "results/step_19_17_v10r3r1_gpu_preflight.json",
            "marker": "results/step_19_17_v10r3r1_force_authority_execution_marker.json",
            "raw": "results/step_19_17_v10r3r1_force_authority_raw",
            "matrix": "results/step_19_17_v10r3r1_force_authority_matrix.json",
        },
        "frozen_inputs": [record(path) for path in dict.fromkeys(frozen_inputs)],
        "frozen_sources": [record(path) for path in frozen_sources],
        "next_stop": "Stop at the Step19 physical-model direction gate after R3-R1 interpretation; do not tune or open a full task automatically.",
    }
    write_new(PROTOCOL, payload)
    checks = [
        ("r3_invalid_only_due_gpu_invisibility", invalid["classification"] == "complete_invalid_before_project_startup_due_sandbox_gpu_invisibility"),
        ("r3_physical_conclusion_forbidden", invalid["physical_conclusion_permitted"] is False),
        ("r3_completed_rows_not_rerun", payload["completed_r3_rows_rerun"] is False),
        ("measurement_contract_identical", payload["measurement_contract"] == r3_protocol["measurement_contract"]),
        ("measurement_gates_identical", payload["measurement_gates"] == r3_protocol["measurement_gates"]),
        ("force_gates_identical", payload["force_authority_gates"] == r3_protocol["force_authority_gates"]),
        ("three_fresh_seeds", [row["seed"] for row in cases] == [192283, 192284, 192285]),
        ("fresh_seed_no_r3_overlap", not ({row["seed"] for row in cases} & {192280, 192281, 192282})),
        ("gpu_preflight_required", payload["environment_contract"]["nvidia_smi_preflight_required"] is True),
        ("no_controller_or_safety_change", not payload["measurement_implementation_change"] and not payload["hard_safety_threshold_change"] and not payload["mechanical_bias_change"]),
        ("no_learning_change", payload["learning_change"] is False),
        ("all_frozen_hashes_match", all(sha256(ROOT / row["path"]) == row["sha256"] for row in payload["frozen_inputs"] + payload["frozen_sources"])),
        ("completed_rows_immutable", payload["execution"]["completed_case_rerun_forbidden"] is True),
        ("stop_gate_frozen", payload["next_stop"].startswith("Stop at the Step19 physical-model direction gate")),
    ]
    passed = all(ok for _, ok in checks)
    write_new(AUDIT, {
        "schema": "step_19_17_v10r3r1_force_authority_protocol_audit_v1",
        "date": "2026-08-26",
        "passed": passed,
        "passed_count": sum(ok for _, ok in checks),
        "check_count": len(checks),
        "protocol_sha256": sha256(PROTOCOL),
        "checks": [{"name": name, "passed": ok} for name, ok in checks],
    })
    print(f"STEP_19_17_V10R3R1_PROTOCOL_AUDIT: {'PASS' if passed else 'FAIL'} ({sum(ok for _, ok in checks)}/{len(checks)})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
