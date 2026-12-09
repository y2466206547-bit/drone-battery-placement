#!/usr/bin/env python3
"""Pre-execution audit of the Step30.9-R2 development protocol."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_30_9r2_development_protocol.json"
OUTPUT = ROOT / "results/step_30_9r2_development_protocol_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite R2 protocol audit")
    p = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    checks = []
    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})
    cases = p["cases"]
    supported = [r for r in cases if r["condition_class"] == "supported"]
    fallback = [r for r in cases if r["condition_class"] == "fallback_probe"]
    faults = [r for r in cases if r["condition_class"] == "fault"]
    candidate = [r for r in supported if r["visual_method"] == "parent_preserving_r2"]
    baseline = [r for r in supported if r["visual_method"] == "terminal_anchor_v9"]
    check("schema", p.get("schema") == "step_30_9r2_development_protocol_v1")
    check("frozen", p.get("status") == "frozen_before_fresh_full_isaac_development")
    check("counts", len(cases) == p["planned_run_count"] == 18 and len(supported) == 12 and len(fallback) == 2 and len(faults) == 4)
    check("unique_ids", len({r["case_id"] for r in cases}) == 18)
    check("baseline", len(baseline) == 4 and {r["arm"] for r in baseline} == {"analytic"})
    check("candidate_dual_arm", len(candidate) == 8 and sum(r["arm"] == "analytic" for r in candidate) == 4 and sum(r["arm"] == "learned" for r in candidate) == 4)
    check("paired_conditions", all(sum(r["condition_id"] == cid for r in candidate) == 2 for cid in {r["condition_id"] for r in baseline}))
    check("fallback_dual_arm", {r["arm"] for r in fallback} == {"analytic", "learned"})
    check("fault_set", {r["fault"] for r in faults} == {"missing_late_frame", "duplicate_rgb", "nonmonotonic_timestamp", "insufficient_quality"})
    check("fresh_namespace", min(r["seed"] for r in cases) >= 309700 and max(r["seed"] for r in cases) <= 309723)
    check("r1_stress_neighbourhood", p["condition_generation"]["r1_failure_neighbourhood_covered"] == "positive_y_heavy_low_friction_stress")
    check("offline_audit_pass", json.loads((ROOT / "results/step_30_9r2_offline_audit.json").read_text())["passed"] is True)
    check("no_method_expansion", p["design"]["threshold_model_physics_or_motion_change"] is False)
    check("independent_user_gate", p["evidence_boundary"]["independent_confirmation_requires_user_gate"] is True)
    check("negative_policy", "no condition" in p["negative_result_policy"])
    check("no_video", p["video_created"] is False)
    frozen = {r["path"]: r for r in p["frozen_inputs"] + p["frozen_sources"]}
    for relative in ("results/step_30_9_protocol.json", "results/step_30_9_sealed_matrix.json", "results/step_30_9r1_development_matrix.json"):
        check(f"prior_result_frozen:{relative}", frozen[relative]["sha256"] == sha256(ROOT / relative))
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
    for relative in p["outputs"].values():
        check(f"output_absent:{relative}", not (ROOT / relative).exists())
    passed = all(r["passed"] for r in checks)
    result = {"schema": "step_30_9r2_development_protocol_audit_v1", "date": "2026-08-25", "passed": passed, "passed_count": sum(r["passed"] for r in checks), "check_count": len(checks), "protocol_sha256": sha256(PROTOCOL), "checks": checks}
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_9R2_DEVELOPMENT_PROTOCOL_AUDIT: {'PASS' if passed else 'FAIL'} ({result['passed_count']}/{result['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
