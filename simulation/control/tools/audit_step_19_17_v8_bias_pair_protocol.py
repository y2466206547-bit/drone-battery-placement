#!/usr/bin/env python3
"""Audit the frozen Step19.17-v8 original/neutral causal-pair protocol."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_19_17_v8_bias_pair_protocol.json"
OUTPUT = ROOT / "results/step_19_17_v8_bias_pair_protocol_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite v8 bias-pair protocol audit")
    protocol = json.loads(PROTOCOL.read_text())
    cases = protocol["cases"]
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("schema", protocol["schema"] == "step_19_17_v8_bias_pair_protocol_v1")
    check("six_cases", len(cases) == 6 and protocol["planned_run_count"] == 6)
    check("three_conditions", len({row["condition_id"] for row in cases}) == 3)
    check("two_arms", {row["bias_arm"] for row in cases} == {"original_bias", "neutral_bias"})
    check("analytic_only", all(row["arm"] == "analytic" for row in cases))
    check("fresh_namespace", {row["seed"] for row in cases} == {192230, 192231, 192232})
    prior_seeds: set[int] = set()
    for relative in (
        "results/step_19_17_development_protocol.json",
        "results/step_19_17_v2_development_protocol.json",
        "results/step_19_17_v3_development_protocol.json",
        "results/step_19_17_v4_development_protocol.json",
        "results/step_19_17_v5_development_protocol.json",
        "results/step_19_17_v7_probe_protocol.json",
    ):
        prior_seeds.update(row["seed"] for row in json.loads((ROOT / relative).read_text())["cases"])
    prior_seeds.update({192200, 192210, 192211, 192212})
    check("no_prior_seed_overlap", {192230, 192231, 192232}.isdisjoint(prior_seeds))
    paired = True
    for condition in {row["condition_id"] for row in cases}:
        rows = [row for row in cases if row["condition_id"] == condition]
        paired = paired and len(rows) == 2 and rows[0]["seed"] == rows[1]["seed"] and rows[0]["arguments"] == rows[1]["arguments"]
    check("exact_matched_pairs", paired)
    contrast = protocol["causal_contrast"]
    check("registered_contrast", contrast["original"] == {"mechanical_y_bias_mm": -3.0, "mechanical_roll_bias_deg": -0.45} and contrast["neutral"] == {"mechanical_y_bias_mm": 0.0, "mechanical_roll_bias_deg": 0.0})
    check("joint_change_limit_registered", "not identifiable" in contrast["joint_change_limitation"])
    isolation = json.loads((ROOT / "results/step_19_17_v8_neutral_bias_isolation_audit.json").read_text())
    check("isolation_audit_passed", isolation["passed"] is True)
    for row in protocol["frozen_inputs"] + protocol["frozen_sources"]:
        path = ROOT / str(row["path"])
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
        "schema": "step_19_17_v8_bias_pair_protocol_audit_v1",
        "date": "2026-08-26",
        "passed": passed,
        "passed_count": sum(bool(row["passed"]) for row in checks),
        "check_count": len(checks),
        "protocol_sha256": sha256(PROTOCOL),
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(
        f"STEP_19_17_V8_BIAS_PAIR_PROTOCOL_AUDIT: "
        f"{'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
