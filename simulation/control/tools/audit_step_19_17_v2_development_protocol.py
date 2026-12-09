#!/usr/bin/env python3
"""Pre-execution audit for the frozen Step19.17-v2 development protocol."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_19_17_v2_development_protocol.json"
OUTPUT = ROOT / "results/step_19_17_v2_development_protocol_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step19.17-v2 audit")
    protocol = json.loads(PROTOCOL.read_text())
    cases = protocol["cases"]
    checks = []

    def check(name: str, value: bool) -> None:
        checks.append({"name": name, "passed": bool(value)})

    candidate = [r for r in cases if r["physical_system"] == "step19_17_v2_candidate_r2"]
    baseline = [r for r in cases if r["physical_system"] == "step19_16_current_r2"]
    prior_protocol = json.loads((ROOT / "results/step_19_17_development_protocol.json").read_text())
    prior_seeds = {r["seed"] for r in prior_protocol["cases"]}
    frozen_seeds = {r["seed"] for r in cases}
    values = protocol["candidate"]

    check("schema", protocol["schema"] == "step_19_17_v2_development_protocol_v1")
    check("counts", len(cases) == protocol["planned_run_count"] == 9 and len(candidate) == 6 and len(baseline) == 3)
    check("unique_case_ids", len({r["case_id"] for r in cases}) == 9)
    check("paired_conditions", all(sum(r["condition_id"] == b["condition_id"] for r in candidate) == 2 for b in baseline))
    check("candidate_dual_arms", sum(r["arm"] == "analytic" for r in candidate) == 3 and sum(r["arm"] == "learned" for r in candidate) == 3)
    check("fresh_namespace", frozen_seeds == {191800, 191801, 191802})
    check("no_v1_seed_overlap", frozen_seeds.isdisjoint(prior_seeds))
    check("v1_complete_negative_preserved", json.loads((ROOT / "results/step_19_17_development_analysis_v2.json").read_text())["classification"] == "complete_negative_v1_candidate")
    check("readonly_diagnosis_passed", json.loads((ROOT / "results/step_19_17_readonly_failure_boundary.json").read_text())["passed"] is True)
    check("no_learning_or_visual_change", "R2/RL/LfD unchanged" in protocol["scope"])
    check("reachable_clearance_pair", values["extraction_clearance_guard_mm"] == 0.42 and values["extraction_clearance_release_mm"] == 0.48)
    check("clearance_hysteresis", 0.30 < values["extraction_clearance_guard_mm"] < values["extraction_clearance_release_mm"] < 0.50)
    check("contact_force_below_rated", 40.0 < values["contact_close_force_n"] == 50.0 < 235.0)
    check("transport_force_below_rated", values["contact_close_force_n"] < values["new_transport_force_n"] == 120.0 < 235.0)
    check("no_attachment", values["attachment"] is False)
    check("hard_safety_unchanged", values["hard_safety_threshold_change"] is False)

    for row in protocol["frozen_inputs"] + protocol["frozen_sources"]:
        path = ROOT / row["path"]
        check(f"exists:{row['path']}", path.is_file())
        check(f"size:{row['path']}", path.is_file() and path.stat().st_size == row["bytes"])
        check(f"hash:{row['path']}", path.is_file() and sha256(path) == row["sha256"])
        if row["path"].endswith(".py"):
            try:
                ast.parse(path.read_text())
                syntax_ok = True
            except SyntaxError:
                syntax_ok = False
            check(f"syntax:{row['path']}", syntax_ok)

    for relative in protocol["outputs"].values():
        check(f"absent:{relative}", not (ROOT / relative).exists())

    passed = all(row["passed"] for row in checks)
    result = {
        "schema": "step_19_17_v2_development_protocol_audit_v1", "date": "2026-08-25",
        "passed": passed, "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks), "protocol_sha256": sha256(PROTOCOL), "checks": checks,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V2_PROTOCOL_AUDIT: {'PASS' if passed else 'FAIL'} ({result['passed_count']}/{result['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
