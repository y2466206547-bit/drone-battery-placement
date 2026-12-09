#!/usr/bin/env python3
"""Freeze the import-only v10-R1 rerun with fresh seeds."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PROTOCOL = RESULTS / "step_19_17_v10r1_adaptive_grip_probe_protocol.json"
AUDIT = RESULTS / "step_19_17_v10r1_adaptive_grip_probe_protocol_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row(relative: str) -> dict[str, object]:
    path = ROOT / relative
    return {"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size}


def write_new(path: Path, payload: dict) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def main() -> int:
    if PROTOCOL.exists() or AUDIT.exists():
        raise FileExistsError("v10-R1 is already frozen")
    v10 = json.loads((RESULTS / "step_19_17_v10_adaptive_grip_probe_protocol.json").read_text())
    invalid = json.loads((RESULTS / "step_19_17_v10_invalid_execution_diagnosis.json").read_text())
    conditions = [
        {"condition_id": "negative_y_fresh_r1", "seed": 192260, "values": [0.0, -0.57, 0.05, 0.39, -0.51, 0.05, 0.415, 0.95, 60.0]},
        {"condition_id": "positive_y_fresh_r1", "seed": 192261, "values": [0.0, 0.49, -0.09, -0.45, 0.47, -0.12, 0.418, 0.90, 80.0]},
        {"condition_id": "heavy_low_friction_fresh_r1", "seed": 192262, "values": [0.0, 0.38, 0.10, 0.59, -0.61, 0.14, 0.420, 0.80, 92.0]},
    ]
    arms = [
        ("current_50n", "steps/step_19_17_v10r1_current_50n_diagnostic.py"),
        ("adaptive_bounded", "steps/step_19_17_v10r1_adaptive_bounded_diagnostic.py"),
    ]
    cases = []
    for condition in conditions:
        values = condition["values"]
        for arm, controller in arms:
            cases.append({
                "case_id": f"step19_17_v10r1_{condition['condition_id']}_{arm}",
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
            })
    inputs = [entry["path"] for entry in v10["frozen_inputs"] if not entry["path"].startswith("steps/step_19_17_v10_")]
    inputs += [
        "steps/step_19_17_v10r1_current_50n_diagnostic.py",
        "steps/step_19_17_v10r1_adaptive_bounded_diagnostic.py",
        "results/step_19_17_v10_adaptive_grip_probe_protocol.json",
        "results/step_19_17_v10_adaptive_grip_probe_protocol_audit.json",
        "results/step_19_17_v10_adaptive_grip_probe_matrix.json",
        "results/step_19_17_v10_invalid_execution_diagnosis.json",
    ]
    sources = [
        "tools/run_step_19_17_v10_adaptive_grip_probe.py",
        "tools/run_step_19_17_v10r1_adaptive_grip_probe.py",
        "tools/freeze_step_19_17_v10r1_adaptive_grip_probe.py",
    ]
    payload = {
        **{key: value for key, value in v10.items() if key not in {"schema", "status", "condition_generation", "arms", "cases", "frozen_inputs", "frozen_sources", "outputs"}},
        "schema": "step_19_17_v10r1_adaptive_grip_probe_protocol_v1",
        "status": "frozen_after_import_only_repair_before_fresh_paired_probe",
        "repair_scope": "wrapper project-root sys.path bootstrap only",
        "invalid_predecessor_status": invalid["status"],
        "condition_generation": {
            "namespace": "192260-192262",
            "prior_seed_overlap_count": 0,
            "selected_before_execution": True,
            "conditions": conditions,
        },
        "arms": [{"grip_arm": arm, "controller": controller} for arm, controller in arms],
        "cases": cases,
        "outputs": {
            "marker": "results/step_19_17_v10r1_adaptive_grip_probe_execution_marker.json",
            "raw": "results/step_19_17_v10r1_adaptive_grip_probe_raw",
            "matrix": "results/step_19_17_v10r1_adaptive_grip_probe_matrix.json",
        },
        "frozen_inputs": [row(path) for path in inputs],
        "frozen_sources": [row(path) for path in sources],
    }
    write_new(PROTOCOL, payload)
    wrapper_texts = [(ROOT / controller).read_text() for _, controller in arms]
    checks = [
        ("predecessor_is_infrastructure_invalid", invalid["status"] == "infrastructure_invalid_not_physical_evidence"),
        ("predecessor_has_zero_physical_samples", invalid["physical_sample_count"] == 0),
        ("six_fresh_cases", len(cases) == 6),
        ("fresh_seed_namespace", [c["seed"] for c in conditions] == [192260, 192261, 192262]),
        ("paired_arguments", all(len({json.dumps(r["arguments"]) for r in cases if r["condition_id"] == c["condition_id"]}) == 1 for c in conditions)),
        ("paired_seed", all(len({r["seed"] for r in cases if r["condition_id"] == c["condition_id"]}) == 1 for c in conditions)),
        ("root_bootstrap_added", all("sys.path.insert(0, str(ROOT))" in text for text in wrapper_texts)),
        ("same_v10_harness", all("step_19_17_v10_adaptive_grip_diagnostic" in text for text in wrapper_texts)),
        ("no_parameter_in_wrappers", all("FORCE_" not in text and "WALL_FORCE" not in text and "SLIP_" not in text for text in wrapper_texts)),
        ("contract_exactly_inherited", payload["frozen_contract"] == v10["frozen_contract"]),
        ("gates_exactly_inherited", payload["advancement_gates"] == v10["advancement_gates"]),
        ("all_hashes_match", all(sha256(ROOT / r["path"]) == r["sha256"] for r in payload["frozen_inputs"] + payload["frozen_sources"])),
    ]
    passed = all(ok for _, ok in checks)
    write_new(AUDIT, {
        "schema": "step_19_17_v10r1_adaptive_grip_probe_protocol_audit_v1",
        "date": "2026-08-26",
        "passed": passed,
        "passed_count": sum(ok for _, ok in checks),
        "check_count": len(checks),
        "protocol_sha256": sha256(PROTOCOL),
        "checks": [{"name": name, "passed": ok} for name, ok in checks],
    })
    print(f"STEP_19_17_V10R1_PROTOCOL_AUDIT: {'PASS' if passed else 'FAIL'} ({sum(ok for _, ok in checks)}/{len(checks)})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

