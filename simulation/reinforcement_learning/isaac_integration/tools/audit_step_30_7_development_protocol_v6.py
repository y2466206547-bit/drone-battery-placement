#!/usr/bin/env python3
"""Audit Step-30.7 v6 before execution."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_30_7_development_protocol_v6.json"
OUTPUT = ROOT / "results/step_30_7_development_protocol_v6_audit.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step30.7 v6 audit")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    v5 = json.loads((ROOT / protocol["v5_protocol_path"]).read_text(encoding="utf-8"))
    failure = json.loads((ROOT / protocol["v5_authority_failure_path"]).read_text(encoding="utf-8"))
    checks: list[dict[str, object]] = []

    def check(name: str, value: bool) -> None:
        checks.append({"name": name, "passed": bool(value)})

    check("schema", protocol["schema"] == "step_30_7_development_protocol_v6")
    check("status", protocol["status"] == "frozen_after_v5_authority_failure_before_v6_execution")
    check("v5_hash", sha(ROOT / protocol["v5_protocol_path"]) == protocol["v5_protocol_sha256"])
    check("failure_hash", sha(ROOT / protocol["v5_authority_failure_path"]) == protocol["v5_authority_failure_sha256"])
    check("v5_both_task_success", failure["analytic_success"] is True and failure["learned_task_success"] is True)
    check("v5_zero_unsafe", failure["physical_unsafe_event_count"] == 0)
    check("v5_authority_gate_failed", failure["learned_authority_fraction"] == 0.018 and failure["failed_learned_gate"] == "learned_authority_fraction_at_least_0.80")
    check("sealed_not_tuned", protocol["step30_6_shared_sealed_accessed_for_tuning"] is False)
    check("bounded_changes_exact", protocol["bounded_change"] == [
        "policy_velocity_dt_from_one_physics_frame_to_six_frame_hold_interval",
        "orientation_observation_from_cumulative_command_to_fk_target_minus_tool_error"
    ])
    for key in ("policy", "vision", "observation_contract", "action_contract", "safety", "v1_acceptance", "grasp_transform_calibration_path", "grasp_transform_calibration_sha256"):
        check(f"same_{key}", protocol[key] == v5[key])
    check(
        "same_cases",
        [(x["condition_id"], x["arm"], x["fault"], x["arguments"]) for x in protocol["cases"]]
        == [(x["condition_id"], x["arm"], x["fault"], x["arguments"]) for x in v5["cases"]]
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
    check("result_absent", not (ROOT / "results/step_30_7_development_v6.json").exists())
    check("raw_absent", not (ROOT / "results/step_30_7_development_raw_v6").exists())
    passed = all(bool(row["passed"]) for row in checks)
    output = {
        "schema": "step_30_7_development_protocol_v6_audit",
        "date": "2026-08-23",
        "passed": passed,
        "passed_count": sum(bool(row["passed"]) for row in checks),
        "check_count": len(checks),
        "protocol_sha256": sha(PROTOCOL),
        "checks": checks
    }
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_7_DEVELOPMENT_PROTOCOL_V6_AUDIT: {'PASS' if passed else 'FAIL'} ({output['passed_count']}/{output['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
