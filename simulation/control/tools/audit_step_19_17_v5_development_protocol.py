#!/usr/bin/env python3
"""Pre-execution audit for Step19.17-v5 development."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_19_17_v5_development_protocol.json"
OUTPUT = ROOT / "results/step_19_17_v5_development_protocol_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step19.17-v5 audit")
    protocol = json.loads(PROTOCOL.read_text())
    cases = protocol["cases"]
    checks = []

    def check(name: str, value: bool) -> None:
        checks.append({"name": name, "passed": bool(value)})

    candidate = [row for row in cases if row["physical_system"] == "step19_17_v5_candidate_r2"]
    baseline = [row for row in cases if row["physical_system"] == "step19_16_current_r2"]
    prior_seeds = set()
    for relative in (
        "results/step_19_17_development_protocol.json",
        "results/step_19_17_v2_development_protocol.json",
        "results/step_19_17_v3_development_protocol.json",
        "results/step_19_17_v4_development_protocol.json",
    ):
        prior_seeds.update(row["seed"] for row in json.loads((ROOT / relative).read_text())["cases"])
    values = protocol["candidate"]
    seeds = {row["seed"] for row in cases}
    logic_audit = json.loads((ROOT / "results/step_19_17_v5_hysteresis_control_audit.json").read_text())

    check("schema", protocol["schema"] == "step_19_17_v5_development_protocol_v1")
    check("counts", len(cases) == 9 and len(candidate) == 6 and len(baseline) == 3)
    check("unique_ids", len({row["case_id"] for row in cases}) == 9)
    check("paired", all(sum(row["condition_id"] == base["condition_id"] for row in candidate) == 2 for base in baseline))
    check("dual_arms", sum(row["arm"] == "analytic" for row in candidate) == 3 and sum(row["arm"] == "learned" for row in candidate) == 3)
    check("fresh_namespace", seeds == {192100, 192101, 192102})
    check("no_prior_seed_overlap", seeds.isdisjoint(prior_seeds))
    check("hysteresis_audit_passed", logic_audit["passed"] is True and logic_audit["passed_count"] == logic_audit["check_count"])
    check("hysteresis_contract", values["side_enter_force_n"] == 2.0 and values["side_exit_force_n"] == 0.75 and values["side_imbalance_deadband_n"] == 0.50 and values["exit_dwell_steps"] == 8)
    check("full_guide_bounded_contract", values["load_transfer_overlap_mm"] == 200.0 and values["load_transfer_enable_force_n"] == 18.0)
    check("enable_below_hard_support_limit", values["load_transfer_enable_force_n"] < values["hard_support_force_max_safe_n"] == 20.0)
    check("baseline_guard", values["clearance_guard_release_mm"] == [0.30, 0.40])
    check("no_new_truth_control", values["new_true_bay_or_clearance_control"] is False)
    check("forces_below_rated", 40.0 < values["contact_close_force_n"] < values["new_transport_force_n"] < 235.0)
    check("hard_safety_unchanged", values["hard_safety_threshold_change"] is False)
    check("no_attachment", values["attachment"] is False)
    check("learning_visual_unchanged", "R2/RL/LfD unchanged" in protocol["scope"])
    check("physical_both_signs_not_overclaimed", protocol["acceptance"]["both_physical_unload_signs_required"] is False and values["controlled_dual_sign_logic_audit_only"] is True)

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
    result = {
        "schema": "step_19_17_v5_development_protocol_audit_v1",
        "date": "2026-08-25",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "protocol_sha256": sha256(PROTOCOL),
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V5_PROTOCOL_AUDIT: {'PASS' if passed else 'FAIL'} ({result['passed_count']}/{result['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
