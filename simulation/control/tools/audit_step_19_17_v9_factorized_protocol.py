#!/usr/bin/env python3
"""Audit the frozen Step19.17-v9 four-arm factorized protocol."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_19_17_v9_factorized_protocol.json"
OUTPUT = ROOT / "results/step_19_17_v9_factorized_protocol_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite v9 factorized protocol audit")
    protocol = json.loads(PROTOCOL.read_text())
    cases = protocol["cases"]
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    expected_arms = {"original", "y_neutral", "roll_neutral", "both_neutral"}
    check("schema", protocol["schema"] == "step_19_17_v9_factorized_protocol_v1")
    check("twelve_cases", len(cases) == 12 and protocol["planned_run_count"] == 12)
    check("four_arms", {row["factor_arm"] for row in cases} == expected_arms)
    check("three_conditions", len({row["condition_id"] for row in cases}) == 3)
    check("fresh_namespace", {row["seed"] for row in cases} == {192240, 192241, 192242})
    prior_seeds: set[int] = set()
    for relative in (
        "results/step_19_17_development_protocol.json",
        "results/step_19_17_v2_development_protocol.json",
        "results/step_19_17_v3_development_protocol.json",
        "results/step_19_17_v4_development_protocol.json",
        "results/step_19_17_v5_development_protocol.json",
        "results/step_19_17_v7_probe_protocol.json",
        "results/step_19_17_v8_bias_pair_protocol.json",
    ):
        prior_seeds.update(row["seed"] for row in json.loads((ROOT / relative).read_text())["cases"])
    prior_seeds.update({192200, 192210, 192211, 192212})
    check("no_prior_seed_overlap", {192240, 192241, 192242}.isdisjoint(prior_seeds))
    exact = True
    for condition in {row["condition_id"] for row in cases}:
        rows = [row for row in cases if row["condition_id"] == condition]
        exact = exact and len(rows) == 4 and {row["factor_arm"] for row in rows} == expected_arms
        exact = exact and len({row["seed"] for row in rows}) == 1
        exact = exact and len({json.dumps(row["arguments"]) for row in rows}) == 1
    check("exact_four_arm_pairs", exact)
    design = protocol["factor_design"]
    check("short_scope_50mm", design["diagnostic_travel_mm"] == 50.0 and design["full_task_success_claim"] is False)
    check("single_factor_gate", protocol["single_arm_advancement_gate"]["eligible_arms"] == ["y_neutral", "roll_neutral"])
    check("wall_regression_margin_frozen", protocol["single_arm_advancement_gate"]["maximum_paired_wall_force_regression_n"] == 0.50)
    check("no_safety_change", protocol["single_arm_advancement_gate"]["hard_safety_threshold_change"] is False)
    v1 = json.loads((ROOT / "results/step_19_17_v9_factorized_isolation_audit.json").read_text())
    v2 = json.loads((ROOT / "results/step_19_17_v9_factorized_isolation_audit_v2.json").read_text())
    v3 = json.loads((ROOT / "results/step_19_17_v9_factorized_isolation_audit_v3.json").read_text())
    check("v1_failure_retained", v1["passed"] is False)
    check("v2_isolation_passed", v2["passed"] is True)
    check("v3_final_isolation_passed", v3["passed"] is True)
    for row in protocol["frozen_inputs"] + protocol["frozen_sources"]:
        path = ROOT / row["path"]
        check(f"exists:{row['path']}", path.is_file())
        check(f"size:{row['path']}", path.is_file() and path.stat().st_size == row["bytes"])
        check(f"hash:{row['path']}", path.is_file() and sha256(path) == row["sha256"])
        if str(row["path"]).endswith(".py"):
            try:
                ast.parse(path.read_text())
                syntax = True
            except SyntaxError:
                syntax = False
            check(f"syntax:{row['path']}", syntax)
    for relative in protocol["outputs"].values():
        check(f"absent:{relative}", not (ROOT / relative).exists())
    passed = all(bool(row["passed"]) for row in checks)
    payload = {
        "schema": "step_19_17_v9_factorized_protocol_audit_v1",
        "date": "2026-08-26",
        "passed": passed,
        "passed_count": sum(bool(row["passed"]) for row in checks),
        "check_count": len(checks),
        "protocol_sha256": sha256(PROTOCOL),
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(
        f"STEP_19_17_V9_FACTORIZED_PROTOCOL_AUDIT: "
        f"{'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
