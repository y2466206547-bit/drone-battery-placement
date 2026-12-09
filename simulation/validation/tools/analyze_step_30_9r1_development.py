#!/usr/bin/env python3
"""Immutable semantic analysis of the completed Step30.9-R1 development matrix."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results/step_30_9r1_development_matrix.json"
PROTOCOL = ROOT / "results/step_30_9r1_development_protocol.json"
OUTPUT = ROOT / "results/step_30_9r1_development_analysis.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step30.9-R1 development analysis")
    raw_hash_before = sha256(RAW)
    payload = json.loads(RAW.read_text(encoding="utf-8"))
    rows = []
    for run in payload["runs"]:
        log_path = ROOT / run["console_log"]
        text = log_path.read_text(encoding="utf-8", errors="replace")
        actual_unsafe = bool(
            re.search(
                r"Unsafe (?:gripper-bay|sustained|old-|new-)|"
                r"geometrically crossed|geometrically penetrated|"
                r"visible robot/gripper assembly intersects",
                text,
                re.I,
            )
        )
        forbidden_zero = all(
            float(run["metrics"].get(key, -1.0)) == 0.0
            for key in (
                "max_gripper_bay_force_n", "max_battery_carrier_force_n",
                "max_gripper_carrier_force_n", "max_robot_carrier_force_n",
                "max_gripper_workcell_force_n", "max_robot_workcell_force_n",
            )
        )
        condition_class = run["condition_class"]
        fault_contract = None
        if condition_class == "fault":
            policy = run["policy_summary"]
            fault_contract = bool(
                run["result"]
                == "FAILED - Wrist old-battery multiview localization did not satisfy the pre-contact control gate"
                and run["visual_summary"]["accepted"] is False
                and (run["visual_summary"].get("controlled_fault_injection") or {}).get("fault") == run["fault"]
                and int(policy.get("policy_decision_count") or 0) == 0
                and int(policy.get("learned_decision_count") or 0) == 0
                and policy.get("controller_failed") is True
                and not run["contacts"]
            )
        rows.append({
            "case_id": run["case_id"],
            "condition_class": condition_class,
            "visual_method": run["visual_method"],
            "arm": run["arm"],
            "result": run["result"],
            "visual_accepted": run["visual_summary"]["accepted"],
            "policy_decision_count": run["policy_summary"].get("policy_decision_count"),
            "corrected_no_unsafe_text": not actual_unsafe,
            "six_forbidden_contacts_zero": forbidden_zero,
            "corrected_safe": not actual_unsafe and forbidden_zero,
            "fault_fail_closed_contract": fault_contract,
            "raw_runner_no_unsafe_text": run["gates"].get("no_unsafe_text"),
            "raw_runner_valid": run["valid_run"],
            "raw_console_sha256": run["console_sha256"],
        })
    supported = [row for row in rows if row["condition_class"] == "supported"]
    baseline = [row for row in supported if row["visual_method"] == "terminal_anchor_v9"]
    candidate = [row for row in supported if row["visual_method"] == "late_route_consensus_r1"]
    faults = [row for row in rows if row["condition_class"] == "fault"]
    candidate_failures = [row for row in candidate if row["result"] != "SUCCESS"]
    original_hashes_unchanged = all(
        sha256(ROOT / row["path"]) == row["sha256"]
        for row in json.loads(PROTOCOL.read_text(encoding="utf-8"))["frozen_inputs"]
        if row["path"] in {"results/step_30_9_protocol.json", "results/step_30_9_sealed_matrix.json"}
    )
    analysis = {
        "schema": "step_30_9r1_development_analysis_v1",
        "date": "2026-08-25",
        "classification": "complete_development_negative_not_independent_confirmation",
        "raw_matrix_path": RAW.relative_to(ROOT).as_posix(),
        "raw_matrix_sha256": raw_hash_before,
        "raw_matrix_modified": sha256(RAW) != raw_hash_before,
        "original_step30_9_hashes_unchanged": original_hashes_unchanged,
        "semantic_corrections": [
            {
                "raw_issue": "generic penetration regex matched normal zero-penetration precenter diagnostics",
                "correction": "match only explicit unsafe/crossed/penetrated/intersects failure phrases",
                "raw_rows_affected": 12,
            },
            {
                "raw_issue": "fault contract required policy log absence although controller writes a zero-decision shutdown log",
                "correction": "require zero policy/learned decisions, controller_failed true, and no contact",
                "raw_rows_affected": 4,
            },
            {
                "raw_issue": "binary float made logged 58.50-58.30 evaluate slightly above 0.20 mm",
                "correction": "report as audit-only boundary artifact; it does not change task outcomes",
                "raw_rows_affected": 1,
            },
        ],
        "rows": rows,
        "aggregate": {
            "complete_runs": len(rows),
            "corrected_safe_runs": sum(row["corrected_safe"] for row in rows),
            "baseline_task_success": sum(row["result"] == "SUCCESS" for row in baseline),
            "baseline_task_runs": len(baseline),
            "candidate_visual_acceptance": sum(row["visual_accepted"] is True for row in candidate),
            "candidate_visual_runs": len(candidate),
            "candidate_analytic_task_success": sum(row["result"] == "SUCCESS" for row in candidate if row["arm"] == "analytic"),
            "candidate_analytic_runs": sum(row["arm"] == "analytic" for row in candidate),
            "candidate_learned_task_success": sum(row["result"] == "SUCCESS" for row in candidate if row["arm"] == "learned"),
            "candidate_learned_runs": sum(row["arm"] == "learned" for row in candidate),
            "fault_fail_closed": sum(row["fault_fail_closed_contract"] is True for row in faults),
            "fault_runs": len(faults),
        },
        "candidate_failures": {
            "count": len(candidate_failures),
            "case_ids": [row["case_id"] for row in candidate_failures],
            "shared_condition_id": "positive_y_heavy_low_friction",
            "shared_failure_state": "release_latch",
            "before_any_rl_policy_decision": all(int(row["policy_decision_count"] or 0) == 0 for row in candidate_failures),
            "baseline_same_condition_result": next(
                row["result"] for row in baseline
                if "positive_y_heavy_low_friction" in row["case_id"]
            ),
            "baseline_correction_y_mm": 0.3578,
            "candidate_correction_y_mm": [-0.0354, 0.0032],
            "inference": (
                "R1 changed the authorized correction even when the frozen terminal-anchor method was already accepted. "
                "The paired repeated release-latch failure supports correction regression, not an RL failure."
            ),
        },
        "decision": {
            "r1_accepted_for_independent_confirmation": False,
            "reason": "candidate full-task non-regression gate failed in 2 of 8 supported runs",
            "recommended_next_candidate": "R2 preserve frozen parent output whenever parent is accepted; invoke late-route consensus only as a fallback when the sole parent rejection is terminal_or_final_route_quality_anchor_available",
            "threshold_change_recommended": False,
            "rl_model_change_recommended": False,
            "physics_change_recommended": False,
        },
    }
    OUTPUT.write_text(json.dumps(analysis, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        "STEP_30_9R1_DEVELOPMENT_ANALYSIS: COMPLETE_NEGATIVE "
        f"(safe={analysis['aggregate']['corrected_safe_runs']}/16, "
        f"candidate={analysis['aggregate']['candidate_analytic_task_success'] + analysis['aggregate']['candidate_learned_task_success']}/8, "
        f"faults={analysis['aggregate']['fault_fail_closed']}/4)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
