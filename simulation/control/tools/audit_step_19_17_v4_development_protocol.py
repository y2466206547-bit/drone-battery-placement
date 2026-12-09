#!/usr/bin/env python3
"""Pre-execution audit for Step19.17-v4 development."""

from __future__ import annotations

import ast, hashlib, json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]; PROTOCOL = ROOT / "results/step_19_17_v4_development_protocol.json"; OUTPUT = ROOT / "results/step_19_17_v4_development_protocol_audit.json"
def sha256(path: Path) -> str: return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists(): raise FileExistsError("Refusing to overwrite Step19.17-v4 audit")
    p = json.loads(PROTOCOL.read_text()); cases = p["cases"]; checks = []
    def check(name: str, value: bool) -> None: checks.append({"name": name, "passed": bool(value)})
    candidate = [r for r in cases if r["physical_system"] == "step19_17_v4_candidate_r2"]; baseline = [r for r in cases if r["physical_system"] == "step19_16_current_r2"]; prior = set()
    for rel in ("results/step_19_17_development_protocol.json", "results/step_19_17_v2_development_protocol.json", "results/step_19_17_v3_development_protocol.json"): prior.update(r["seed"] for r in json.loads((ROOT / rel).read_text())["cases"])
    values = p["candidate"]; seeds = {r["seed"] for r in cases}
    check("schema", p["schema"] == "step_19_17_v4_development_protocol_v1"); check("counts", len(cases) == 9 and len(candidate) == 6 and len(baseline) == 3); check("unique_ids", len({r["case_id"] for r in cases}) == 9); check("paired", all(sum(r["condition_id"] == b["condition_id"] for r in candidate) == 2 for b in baseline)); check("dual_arms", sum(r["arm"] == "analytic" for r in candidate) == 3 and sum(r["arm"] == "learned" for r in candidate) == 3); check("fresh_namespace", seeds == {192000, 192001, 192002}); check("no_prior_seed_overlap", seeds.isdisjoint(prior)); check("directional_audit_passed", json.loads((ROOT / "results/step_19_17_v4_directional_control_audit.json").read_text())["passed"] is True); check("signed_force_contract", values["side_activation_force_n"] == 2.0 and values["side_imbalance_deadband_n"] == 0.50 and values["directional_reference_offset_mm"] == 0.50); check("baseline_guard", values["clearance_guard_release_mm"] == [0.30, 0.40]); check("no_new_truth_control", values["new_true_bay_or_clearance_control"] is False); check("forces_below_rated", 40.0 < values["contact_close_force_n"] < values["new_transport_force_n"] < 235.0); check("hard_safety_unchanged", values["hard_safety_threshold_change"] is False); check("no_attachment", values["attachment"] is False); check("learning_visual_unchanged", "R2/RL/LfD unchanged" in p["scope"])
    for row in p["frozen_inputs"] + p["frozen_sources"]:
        path = ROOT / row["path"]; check(f"exists:{row['path']}", path.is_file()); check(f"size:{row['path']}", path.is_file() and path.stat().st_size == row["bytes"]); check(f"hash:{row['path']}", path.is_file() and sha256(path) == row["sha256"])
        if row["path"].endswith(".py"):
            try: ast.parse(path.read_text()); syntax = True
            except SyntaxError: syntax = False
            check(f"syntax:{row['path']}", syntax)
    for rel in p["outputs"].values(): check(f"absent:{rel}", not (ROOT / rel).exists())
    passed = all(r["passed"] for r in checks); result = {"schema": "step_19_17_v4_development_protocol_audit_v1", "date": "2026-08-25", "passed": passed, "passed_count": sum(r["passed"] for r in checks), "check_count": len(checks), "protocol_sha256": sha256(PROTOCOL), "checks": checks}; OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n"); print(f"STEP_19_17_V4_PROTOCOL_AUDIT: {'PASS' if passed else 'FAIL'} ({result['passed_count']}/{result['check_count']})"); return 0 if passed else 1


if __name__ == "__main__": raise SystemExit(main())
