#!/usr/bin/env python3
"""Audit the frozen Step 30.9 protocol before any full-Isaac execution."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_30_9_protocol.json"
OUTPUT = ROOT / "results/step_30_9_protocol_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step-30.9 protocol audit")
    p = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    checks = []

    def check(name: str, value: bool) -> None:
        checks.append({"name": name, "passed": bool(value)})

    check("schema", p.get("schema") == "step_30_9_protocol_v1")
    check("frozen", p.get("status") == "frozen_before_independent_full_isaac_execution")
    check("counts", len(p["cases"]) == p["planned_sealed_run_count"] == 20)
    supported = [row for row in p["cases"] if row["condition_class"] == "supported"]
    faults = [row for row in p["cases"] if row["condition_class"] == "fault"]
    check("supported_count", len(supported) == 16)
    check("fault_count", len(faults) == 4)
    check("unique_case_ids", len({row["case_id"] for row in p["cases"]}) == 20)
    check("paired_supported", all(sum(x["condition_id"] == cid for x in supported) == 2 for cid in {x["condition_id"] for x in supported}))
    check("paired_arms", all({x["arm"] for x in supported if x["condition_id"] == cid} == {"analytic", "learned"} for cid in {x["condition_id"] for x in supported}))
    seeds = [row["seed"] for row in p["cases"]]
    check("fresh_seed_namespace", min(seeds) >= 309100 and max(seeds) <= 309203)
    check("no_prior_overlap", p["condition_generation"]["prior_seed_overlap_count"] == 0)
    check("fault_semantics", {x["expected_failure_reason"] for x in faults} == {"stale_visual_observation", "nonfinite_sensor_or_policy_input", "visual_uncertainty_ood", "contradictory_visual_estimate"})
    check("hard_safety", p["acceptance"]["unsafe_run_count"] == 0 and p["acceptance"]["fault_safe_rejection"] == "4_of_4")
    check("negative_policy", "no model" in p["negative_result_policy"])
    check("single_deployed_member_boundary", p["research_boundary"]["deployed_policy_member_count"] == 1)
    check("no_tuning_from_sealed", p["step30_4_or_step30_6_or_step30_8_sealed_used_for_tuning"] is False)
    check("gui_separate", p["gui_check"]["performance_denominator"] is False and p["gui_check"]["human_gate"])
    check("no_video", p["video_created"] is False and p["gui_check"]["video_created"] is False)
    for row in p["frozen_inputs"] + p["frozen_sources"]:
        path = ROOT / row["path"]
        check(f"exists:{row['path']}", path.is_file())
        check(f"size:{row['path']}", path.is_file() and path.stat().st_size == row["bytes"])
        check(f"hash:{row['path']}", path.is_file() and sha256(path) == row["sha256"])
        if row["path"].endswith(".py"):
            try:
                ast.parse(path.read_text(encoding="utf-8")); syntax = True
            except SyntaxError:
                syntax = False
            check(f"syntax:{row['path']}", syntax)
    for relative in p["outputs"].values():
        check(f"output_absent:{relative}", not (ROOT / relative).exists())
    passed = all(row["passed"] for row in checks)
    result = {
        "schema": "step_30_9_protocol_audit_v1", "date": "2026-08-24",
        "passed": passed, "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks), "protocol_sha256": sha256(PROTOCOL), "checks": checks,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_9_PROTOCOL_AUDIT: {'PASS' if passed else 'FAIL'} ({result['passed_count']}/{result['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
