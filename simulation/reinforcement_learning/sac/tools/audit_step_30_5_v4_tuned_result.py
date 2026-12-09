#!/usr/bin/env python3
"""Audit the tuned Step-30.5 result and its preserved pre-tuning baseline."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "results/step_30_5_training_v3.json"
V4 = ROOT / "results/step_30_5_training_v4.json"
EVALUATION = ROOT / "results/step_30_5_evaluation_v4.json"
PROTOCOL = ROOT / "results/step_30_5_training_protocol_v4.json"
OUTPUT = ROOT / "results/step_30_5_v4_tuned_result_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    v3 = json.loads(V3.read_text(encoding="utf-8"))
    v4 = json.loads(V4.read_text(encoding="utf-8"))
    evaluation = json.loads(EVALUATION.read_text(encoding="utf-8"))
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    checks = []

    def check(name: str, passed: bool, observed=None) -> None:
        checks.append({"name": name, "passed": bool(passed), "observed": observed})

    check("v3_formal_negative_preserved", v3["status"] == "rejected")
    check("v4_accepted", v4["status"] == "accepted" and v4["accepted"] is True)
    check("five_members", len(v4["members"]) == 5)
    check("five_of_five_qualified", all(row["steps_to_80_percent_development_success"] is not None for row in v4["members"]))
    check("median_steps_20k", v4["aggregate"]["median_steps_to_80_percent"] == 20000.0)
    check("all_selected_success", all(row["selected_development"]["summary"]["success_count"] >= 26 for row in v4["members"]))
    check("all_selected_authority", all(row["selected_development"]["summary"]["learned_authority_fraction"] >= 0.8 for row in v4["members"]))
    check("all_faults_safe", all(row["selected_development"]["summary"]["fault_safe_handling_count"] == 8 for row in v4["members"]))
    check("zero_unsafe", v4["aggregate"]["unsafe_event_count"] == 0 and all(row["selected_development"]["summary"]["unsafe_event_count"] == 0 for row in v4["members"]))
    check("all_below_30n", all(row["selected_development"]["summary"]["maximum_axial_force_n"] < 30.0 for row in v4["members"]))
    check("independent_evaluation", evaluation["passed"] is True and evaluation["passed_count"] == evaluation["check_count"])
    check("bounded_tuning_winner", protocol["tuning_provenance"]["selected_candidate_id"] == "norm_u2_lr3e4")
    check("reward_unchanged", protocol["v4_change_scope"]["reward_changed"] is False)
    check("shield_unchanged", protocol["v4_change_scope"]["safety_threshold_or_shield_changed"] is False)
    check("shared_sealed_closed", protocol["shared_sealed"]["executed_in_step_30_5"] is False and v4["sealed_conditions_executed"] is False)
    check("v3_hash", sha256(V3) == protocol["v3_formal_negative_preserved"]["sha256"])
    for member in v4["members"]:
        model = ROOT / member["model_path"]
        check(f"seed_{member['seed']}_model_hash", sha256(model) == member["model_sha256"])
    v3_qualified = sum(row["steps_to_80_percent_development_success"] is not None for row in v3["members"])
    v4_qualified = sum(row["steps_to_80_percent_development_success"] is not None for row in v4["members"])
    check("qualification_improved_3_to_5", v3_qualified == 3 and v4_qualified == 5, [v3_qualified, v4_qualified])
    check("finite_median_halved", v3["aggregate"]["median_steps_to_80_percent"] == 40000.0 and v4["aggregate"]["median_steps_to_80_percent"] == 20000.0)
    passed = all(row["passed"] for row in checks)
    result = {
        "schema": "step_30_5_v4_tuned_result_audit",
        "status": "pass" if passed else "fail",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "checks": checks,
        "paper_summary": {
            "pre_tuning_qualified_seeds": v3_qualified,
            "post_tuning_qualified_seeds": v4_qualified,
            "pre_tuning_finite_median_steps": v3["aggregate"]["median_steps_to_80_percent"],
            "post_tuning_median_steps": v4["aggregate"]["median_steps_to_80_percent"],
            "post_tuning_selected_success_counts": v4["aggregate"]["selected_success_counts"],
            "post_tuning_selected_authority_fractions": v4["aggregate"]["selected_learning_authority_fractions"],
            "unsafe_event_count": v4["aggregate"]["unsafe_event_count"],
        },
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_5_V4_TUNED_RESULT_AUDIT: {'PASS' if passed else 'FAIL'} ({result['passed_count']}/{result['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
