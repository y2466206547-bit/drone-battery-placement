#!/usr/bin/env python3
"""Pre-execution audit for Step19.17-v3 development."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_19_17_v3_development_protocol.json"
OUTPUT = ROOT / "results/step_19_17_v3_development_protocol_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step19.17-v3 audit")
    protocol = json.loads(PROTOCOL.read_text()); cases = protocol["cases"]; checks = []
    def check(name: str, value: bool) -> None: checks.append({"name": name, "passed": bool(value)})
    candidate = [r for r in cases if r["physical_system"] == "step19_17_v3_candidate_r2"]
    baseline = [r for r in cases if r["physical_system"] == "step19_16_current_r2"]
    prior_seeds = set()
    for relative in ("results/step_19_17_development_protocol.json", "results/step_19_17_v2_development_protocol.json"):
        prior_seeds.update(r["seed"] for r in json.loads((ROOT / relative).read_text())["cases"])
    values = protocol["candidate"]
    check("schema", protocol["schema"] == "step_19_17_v3_development_protocol_v1")
    check("counts", len(cases) == 9 and len(candidate) == 6 and len(baseline) == 3)
    check("unique_ids", len({r["case_id"] for r in cases}) == 9)
    check("paired", all(sum(r["condition_id"] == b["condition_id"] for r in candidate) == 2 for b in baseline))
    check("dual_candidate_arms", sum(r["arm"] == "analytic" for r in candidate) == 3 and sum(r["arm"] == "learned" for r in candidate) == 3)
    seeds = {r["seed"] for r in cases}
    check("fresh_namespace", seeds == {191900, 191901, 191902})
    check("no_v1_v2_seed_overlap", seeds.isdisjoint(prior_seeds))
    check("diagnosis_passed", json.loads((ROOT / "results/step_19_17_v3_directional_extraction_diagnosis.json").read_text())["passed"] is True)
    check("baseline_guard_restored", values["clearance_guard_release_mm"] == [0.30, 0.40])
    check("observable_transfer_only", values["load_transfer_overlap_mm"] == 40.0 and values["new_true_clearance_control"] is False)
    check("force_below_rated", 40.0 < values["contact_close_force_n"] < values["new_transport_force_n"] < 235.0)
    check("hard_safety_unchanged", values["hard_safety_threshold_change"] is False)
    check("no_attachment", values["attachment"] is False)
    check("no_learning_or_visual_change", "R2/RL/LfD unchanged" in protocol["scope"])
    for row in protocol["frozen_inputs"] + protocol["frozen_sources"]:
        path = ROOT / row["path"]
        check(f"exists:{row['path']}", path.is_file()); check(f"size:{row['path']}", path.is_file() and path.stat().st_size == row["bytes"]); check(f"hash:{row['path']}", path.is_file() and sha256(path) == row["sha256"])
        if row["path"].endswith(".py"):
            try: ast.parse(path.read_text()); syntax = True
            except SyntaxError: syntax = False
            check(f"syntax:{row['path']}", syntax)
    for relative in protocol["outputs"].values(): check(f"absent:{relative}", not (ROOT / relative).exists())
    passed = all(r["passed"] for r in checks)
    result = {"schema": "step_19_17_v3_development_protocol_audit_v1", "date": "2026-08-25", "passed": passed, "passed_count": sum(r["passed"] for r in checks), "check_count": len(checks), "protocol_sha256": sha256(PROTOCOL), "checks": checks}
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V3_PROTOCOL_AUDIT: {'PASS' if passed else 'FAIL'} ({result['passed_count']}/{result['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__": raise SystemExit(main())
