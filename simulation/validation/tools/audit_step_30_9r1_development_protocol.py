#!/usr/bin/env python3
"""Pre-execution audit for the Step30.9-R1 development protocol."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_30_9r1_development_protocol.json"
OUTPUT = ROOT / "results/step_30_9r1_development_protocol_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step30.9-R1 protocol audit")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    checks = []
    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})
    cases = protocol["cases"]
    supported = [row for row in cases if row["condition_class"] == "supported"]
    faults = [row for row in cases if row["condition_class"] == "fault"]
    candidate = [row for row in supported if row["visual_method"] == "late_route_consensus_r1"]
    baseline = [row for row in supported if row["visual_method"] == "terminal_anchor_v9"]
    check("schema", protocol.get("schema") == "step_30_9r1_development_protocol_v1")
    check("frozen", protocol.get("status") == "frozen_before_fresh_full_isaac_development")
    check("counts", len(cases) == protocol["planned_run_count"] == 16 and len(supported) == 12 and len(faults) == 4)
    check("unique_case_ids", len({row["case_id"] for row in cases}) == 16)
    check("baseline_design", len(baseline) == 4 and {row["arm"] for row in baseline} == {"analytic"})
    check("candidate_dual_arm", len(candidate) == 8 and sum(row["arm"] == "analytic" for row in candidate) == 4 and sum(row["arm"] == "learned" for row in candidate) == 4)
    ids = {row["condition_id"] for row in baseline}
    check("paired_conditions", len(ids) == 4 and all(sum(row["condition_id"] == condition_id for row in candidate) == 2 for condition_id in ids))
    check("fresh_namespace", min(row["seed"] for row in cases) >= 309400 and max(row["seed"] for row in cases) <= 309503)
    check("fault_set", {row["fault"] for row in faults} == {"missing_late_frame", "duplicate_rgb", "nonmonotonic_timestamp", "insufficient_quality"})
    check("original_not_confirmation", protocol["evidence_boundary"]["development_is_not_independent_confirmation"] is True)
    check("confirmation_user_gate", protocol["evidence_boundary"]["independent_confirmation_execution_requires_user_gate"] is True)
    check("negative_policy", "no condition" in protocol["negative_result_policy"])
    check("no_video", protocol["video_created"] is False)
    original_protocol = ROOT / "results/step_30_9_protocol.json"
    original_matrix = ROOT / "results/step_30_9_sealed_matrix.json"
    frozen = {row["path"]: row for row in protocol["frozen_inputs"] + protocol["frozen_sources"]}
    check("original_protocol_frozen", frozen["results/step_30_9_protocol.json"]["sha256"] == sha256(original_protocol))
    check("original_matrix_frozen", frozen["results/step_30_9_sealed_matrix.json"]["sha256"] == sha256(original_matrix))
    for relative, row in frozen.items():
        path = ROOT / relative
        check(f"exists:{relative}", path.is_file())
        check(f"size:{relative}", path.is_file() and path.stat().st_size == row["bytes"])
        check(f"hash:{relative}", path.is_file() and sha256(path) == row["sha256"])
        if relative.endswith(".py"):
            try:
                ast.parse(path.read_text(encoding="utf-8")); syntax = True
            except SyntaxError:
                syntax = False
            check(f"syntax:{relative}", syntax)
    for relative in protocol["outputs"].values():
        check(f"output_absent:{relative}", not (ROOT / relative).exists())
    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_30_9r1_development_protocol_audit_v1",
        "date": "2026-08-25", "passed": passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks), "protocol_sha256": sha256(PROTOCOL),
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_9R1_DEVELOPMENT_PROTOCOL_AUDIT: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
