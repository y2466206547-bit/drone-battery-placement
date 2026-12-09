#!/usr/bin/env python3
"""Pre-execution audit for the Step19.17-v6 viability probe."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_19_17_v6_probe_protocol.json"
OUTPUT = ROOT / "results/step_19_17_v6_probe_protocol_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step19.17-v6 probe audit")
    protocol = json.loads(PROTOCOL.read_text())
    checks = []

    def check(name: str, value: bool) -> None:
        checks.append({"name": name, "passed": bool(value)})

    cases = protocol["cases"]
    prior = set()
    for relative in (
        "results/step_19_17_development_protocol.json",
        "results/step_19_17_v2_development_protocol.json",
        "results/step_19_17_v3_development_protocol.json",
        "results/step_19_17_v4_development_protocol.json",
        "results/step_19_17_v5_development_protocol.json",
    ):
        prior.update(row["seed"] for row in json.loads((ROOT / relative).read_text())["cases"])
    prior.add(192200)
    values = protocol["candidate"]
    check("schema", protocol["schema"] == "step_19_17_v6_probe_protocol_v1")
    check("counts", len(cases) == 3 and protocol["planned_run_count"] == 3)
    check("candidate_only_analytic", all(row["physical_system"] == "step19_17_v6_candidate_r2" and row["arm"] == "analytic" for row in cases))
    check("unique_ids", len({row["case_id"] for row in cases}) == 3)
    check("fresh_namespace", {row["seed"] for row in cases} == {192210, 192211, 192212})
    check("no_prior_overlap", {row["seed"] for row in cases}.isdisjoint(prior))
    check("cause_passed", json.loads((ROOT / "results/step_19_17_v6_ik_tolerance_cause.json").read_text())["passed"] is True)
    check("controller_audit_passed", json.loads((ROOT / "results/step_19_17_v6_bounded_force_bias_audit.json").read_text())["passed"] is True)
    check("tolerance_contract", values["extract_ik_position_tolerance_mm"] == 0.01)
    check("bias_contract", values["bias_step_min_max_mm"] == [0.02, 0.08] and values["maximum_absolute_bias_mm"] == 0.60)
    check("axial_pause_contract", values["axial_pause_during_unload"] is True)
    check("no_safety_truth_attachment_change", values["hard_safety_threshold_change"] is False and values["true_bay_or_clearance_control"] is False and values["attachment"] is False)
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
        "schema": "step_19_17_v6_probe_protocol_audit_v1",
        "date": "2026-08-25",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "protocol_sha256": sha256(PROTOCOL),
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V6_PROBE_PROTOCOL_AUDIT: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
