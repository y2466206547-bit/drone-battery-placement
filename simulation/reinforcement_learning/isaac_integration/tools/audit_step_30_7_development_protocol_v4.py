#!/usr/bin/env python3
"""Audit Step-30.7 v4 before execution."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_30_7_development_protocol_v4.json"
OUTPUT = ROOT / "results/step_30_7_development_protocol_v4_audit.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step30.7 v4 audit")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    v3 = json.loads((ROOT / protocol["v3_protocol_path"]).read_text(encoding="utf-8"))
    failure = json.loads((ROOT / protocol["v3_environment_failure_path"]).read_text(encoding="utf-8"))
    checks: list[dict[str, object]] = []

    def check(name: str, value: bool) -> None:
        checks.append({"name": name, "passed": bool(value)})

    check("schema", protocol["schema"] == "step_30_7_development_protocol_v4")
    check("status", protocol["status"] == "frozen_after_v3_environment_failure_before_v4_execution")
    check("v3_hash", sha(ROOT / protocol["v3_protocol_path"]) == protocol["v3_protocol_sha256"])
    check("failure_hash", sha(ROOT / protocol["v3_environment_failure_path"]) == protocol["v3_environment_failure_sha256"])
    check("zero_v3_physics", failure["physics_run_count"] == protocol["v3_physics_run_count"] == 0)
    check("zero_v3_policy", failure["policy_runtime_count"] == protocol["v3_policy_runtime_count"] == 0)
    check("zero_physical_unsafe", failure["physical_unsafe_event_count"] == 0)
    check("bounded", protocol["bounded_change"] == "execution_environment_gpu_access_only")
    for key in ("controller", "policy", "vision", "observation_contract", "action_contract", "safety", "v1_acceptance"):
        check(f"same_{key}", protocol[key] == v3[key])
    check(
        "same_cases",
        [(x["condition_id"], x["arm"], x["fault"], x["arguments"]) for x in protocol["cases"]]
        == [(x["condition_id"], x["arm"], x["fault"], x["arguments"]) for x in v3["cases"]]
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
    check("result_absent", not (ROOT / "results/step_30_7_development_v4.json").exists())
    check("raw_absent", not (ROOT / "results/step_30_7_development_raw_v4").exists())
    passed = all(bool(row["passed"]) for row in checks)
    output = {
        "schema": "step_30_7_development_protocol_v4_audit",
        "date": "2026-08-23",
        "passed": passed,
        "passed_count": sum(bool(row["passed"]) for row in checks),
        "check_count": len(checks),
        "protocol_sha256": sha(PROTOCOL),
        "checks": checks
    }
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_7_DEVELOPMENT_PROTOCOL_V4_AUDIT: {'PASS' if passed else 'FAIL'} ({output['passed_count']}/{output['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
