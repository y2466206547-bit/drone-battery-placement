#!/usr/bin/env python3
"""Pre-execution audit for the Step19.17-v6 causal diagnostic."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_19_17_v6_diagnostic_protocol.json"
OUTPUT = ROOT / "results/step_19_17_v6_diagnostic_protocol_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step19.17-v6 diagnostic audit")
    protocol = json.loads(PROTOCOL.read_text())
    checks = []

    def check(name: str, value: bool) -> None:
        checks.append({"name": name, "passed": bool(value)})

    case = protocol["case"]
    prior_seeds = set()
    for relative in (
        "results/step_19_17_development_protocol.json",
        "results/step_19_17_v2_development_protocol.json",
        "results/step_19_17_v3_development_protocol.json",
        "results/step_19_17_v4_development_protocol.json",
        "results/step_19_17_v5_development_protocol.json",
    ):
        prior_seeds.update(row["seed"] for row in json.loads((ROOT / relative).read_text())["cases"])
    contract = protocol["control_contract"]
    semantics = json.loads((ROOT / "results/step_19_17_v6_contact_semantics_audit.json").read_text())
    check("schema", protocol["schema"] == "step_19_17_v6_diagnostic_protocol_v1")
    check("one_case", protocol["planned_run_count"] == 1)
    check("diagnostic_not_acceptance", case["condition_class"] == "diagnostic_not_acceptance")
    check("fresh_seed", case["seed"] == 192200 and case["seed"] not in prior_seeds)
    check("analytic_only", case["arm"] == "analytic")
    check("semantics_audit_passed", semantics["passed"] is True)
    check("no_v5_control_change", contract["v5_control_change"] is False)
    check("hard_safety_unchanged", contract["hard_safety_threshold_change"] is False)
    check("no_truth_control", contract["true_bay_or_clearance_control"] is False)
    check("no_learning_visual_change", contract["learning_or_visual_change"] is False)
    check("no_attachment", contract["attachment"] is False)
    check("success_not_required", protocol["diagnostic_sufficiency"]["task_success_required"] is False)
    for row in protocol["frozen_inputs"] + protocol["frozen_sources"]:
        path = ROOT / row["path"]
        check(f"exists:{row['path']}", path.is_file())
        check(f"size:{row['path']}", path.is_file() and path.stat().st_size == row["bytes"])
        check(f"hash:{row['path']}", path.is_file() and sha256(path) == row["sha256"])
        if row["path"].endswith(".py"):
            try:
                ast.parse(path.read_text())
                syntax = True
            except SyntaxError:
                syntax = False
            check(f"syntax:{row['path']}", syntax)
    for relative in protocol["outputs"].values():
        check(f"absent:{relative}", not (ROOT / relative).exists())
    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_19_17_v6_diagnostic_protocol_audit_v1",
        "date": "2026-08-25",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "protocol_sha256": sha256(PROTOCOL),
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V6_DIAGNOSTIC_PROTOCOL_AUDIT: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
