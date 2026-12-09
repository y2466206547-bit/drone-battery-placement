#!/usr/bin/env python3
"""Pre-execution audit of the independent Step30.9-R2 confirmation protocol."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_30_9r2_confirmation_protocol_v2.json"
OUTPUT = ROOT / "results/step_30_9r2_confirmation_protocol_audit_v2.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite R2 confirmation protocol audit")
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
    supported_ids = {r["condition_id"] for r in baseline}
    check("schema", p.get("schema") == "step_30_9r2_confirmation_protocol_v2")
    check("frozen", p.get("status") == "frozen_before_independent_full_isaac_confirmation")
    check("counts", len(cases) == p["planned_run_count"] == 30 and len(supported) == 24 and len(fallback) == 2 and len(faults) == 4)
    check("unique_ids", len({r["case_id"] for r in cases}) == 30)
    check("eight_supported_conditions", len(supported_ids) == 8)
    check("baseline_8", len(baseline) == 8 and {r["arm"] for r in baseline} == {"analytic"})
    check("candidate_dual_arm_16", len(candidate) == 16 and sum(r["arm"] == "analytic" for r in candidate) == 8 and sum(r["arm"] == "learned" for r in candidate) == 8)
    check("paired_conditions", all(sum(r["condition_id"] == cid for r in candidate) == 2 for cid in supported_ids))
    check("fallback_dual_arm", {r["arm"] for r in fallback} == {"analytic", "learned"})
    check("fault_set", {r["fault"] for r in faults} == {"missing_late_frame", "duplicate_rgb", "nonmonotonic_timestamp", "insufficient_quality"})
    seeds = {r["seed"] for r in cases}
    check("fresh_namespace", min(seeds) >= 309900 and max(seeds) <= 309923)
    prior_protocols = [
        json.loads((ROOT / "results/step_30_9_protocol.json").read_text()),
        json.loads((ROOT / "results/step_30_9r1_development_protocol.json").read_text()),
        json.loads((ROOT / "results/step_30_9r2_development_protocol.json").read_text()),
    ]
    prior_seeds = {row["seed"] for prior in prior_protocols for row in prior.get("cases", [])}
    check("no_prior_seed_overlap", not seeds.intersection(prior_seeds))
    bounds = prior_protocols[0]["condition_generation"]["supported_factor_bounds"]
    names = ["bay_y_mm", "bay_z_mm", "new_battery_x_mm", "new_battery_y_mm", "new_battery_yaw_deg", "battery_mass_kg", "friction_scale", "wrist_observation_delay_ms"]
    values = [row["values"] for row in p["condition_generation"]["supported_conditions"]]
    check("all_supported_values_inside_original_bounds", all(bounds[name][0] <= row[i] <= bounds[name][1] for row in values for i, name in enumerate(names)))
    prior_values = set()
    for prior in prior_protocols:
        for row in prior.get("condition_generation", {}).get("supported_conditions", []):
            if "values" in row:
                prior_values.add(tuple(row["values"]))
            else:
                prior_values.add(tuple(row.get(name) for name in names))
    check("no_prior_condition_row_reuse", all(tuple(row) not in prior_values for row in values))
    check("development_analysis_pass", json.loads((ROOT / "results/step_30_9r2_development_analysis.json").read_text())["passed"] is True)
    check("no_method_expansion", p["design"]["threshold_model_physics_or_motion_change"] is False)
    check("negative_policy", "no condition" in p["negative_result_policy"])
    check("no_video", p["video_created"] is False)
    frozen = {r["path"]: r for r in p["frozen_inputs"] + p["frozen_sources"]}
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
    result = {
        "schema": "step_30_9r2_confirmation_protocol_audit_v2", "date": "2026-08-25",
        "passed": passed, "passed_count": sum(r["passed"] for r in checks),
        "check_count": len(checks), "protocol_sha256": sha256(PROTOCOL), "checks": checks,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_9R2_CONFIRMATION_PROTOCOL_AUDIT: {'PASS' if passed else 'FAIL'} ({result['passed_count']}/{result['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
