#!/usr/bin/env python3
"""Audit Step-30.7 v5 before execution."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_30_7_development_protocol_v5.json"
OUTPUT = ROOT / "results/step_30_7_development_protocol_v5_audit.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step30.7 v5 audit")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    v4 = json.loads((ROOT / protocol["v4_protocol_path"]).read_text(encoding="utf-8"))
    failure = json.loads((ROOT / protocol["v4_interface_failure_path"]).read_text(encoding="utf-8"))
    calibration = json.loads((ROOT / protocol["grasp_transform_calibration_path"]).read_text(encoding="utf-8"))
    checks: list[dict[str, object]] = []

    def check(name: str, value: bool) -> None:
        checks.append({"name": name, "passed": bool(value)})

    check("schema", protocol["schema"] == "step_30_7_development_protocol_v5")
    check("status", protocol["status"] == "frozen_after_v4_interface_diagnosis_before_v5_execution")
    check("v4_hash", sha(ROOT / protocol["v4_protocol_path"]) == protocol["v4_protocol_sha256"])
    check("failure_hash", sha(ROOT / protocol["v4_interface_failure_path"]) == protocol["v4_interface_failure_sha256"])
    check("calibration_hash", sha(ROOT / protocol["grasp_transform_calibration_path"]) == protocol["grasp_transform_calibration_sha256"])
    check("v4_two_physics", failure["physics_run_count"] == failure["attempted_case_count"] == 2)
    check("v4_zero_physical_unsafe", failure["analytic_physical_unsafe_event_count"] == failure["learned_physical_unsafe_event_count"] == 0)
    check("sealed_not_tuned", protocol["step30_6_shared_sealed_accessed_for_tuning"] is False and calibration["step30_6_shared_sealed_accessed"] is False)
    source_rows = calibration["source_traces"]
    check("three_calibration_traces", len(source_rows) == 3)
    check("calibration_source_hashes", all(sha(ROOT / row["path"]) == row["sha256"] for row in source_rows))
    medians = [statistics.median(row["new_battery_minus_tool_offset_mm"][axis] for row in source_rows) for axis in range(3)]
    check("componentwise_median", medians == calibration["battery_minus_tool_offset_mm"])
    check("bounded_changes_exact", protocol["bounded_change"] == [
        "offline_grasp_transform_from_step30_2_three_trace_componentwise_median",
        "remove_duplicate_visual_reference_addition",
        "flush_policy_runtime_before_isaac_shutdown"
    ])
    for key in ("policy", "vision", "observation_contract", "action_contract", "safety", "v1_acceptance"):
        check(f"same_{key}", protocol[key] == v4[key])
    check(
        "same_cases",
        [(x["condition_id"], x["arm"], x["fault"], x["arguments"]) for x in protocol["cases"]]
        == [(x["condition_id"], x["arm"], x["fault"], x["arguments"]) for x in v4["cases"]]
    )
    for section in ("controller", "runner"):
        path = ROOT / protocol[section]["path"]
        check(f"{section}_hash", path.is_file() and sha(path) == protocol[section]["sha256"])
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            syntax_ok = True
        except SyntaxError:
            syntax_ok = False
        check(f"{section}_syntax", syntax_ok)
    check("result_absent", not (ROOT / "results/step_30_7_development_v5.json").exists())
    check("raw_absent", not (ROOT / "results/step_30_7_development_raw_v5").exists())
    passed = all(bool(row["passed"]) for row in checks)
    output = {
        "schema": "step_30_7_development_protocol_v5_audit",
        "date": "2026-08-23",
        "passed": passed,
        "passed_count": sum(bool(row["passed"]) for row in checks),
        "check_count": len(checks),
        "protocol_sha256": sha(PROTOCOL),
        "checks": checks
    }
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_7_DEVELOPMENT_PROTOCOL_V5_AUDIT: {'PASS' if passed else 'FAIL'} ({output['passed_count']}/{output['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
