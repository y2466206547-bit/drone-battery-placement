#!/usr/bin/env python3
"""Correct the v9 release-latch outcome class and preserve advancement gates."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_19_17_v9_factorized_protocol.json"
MATRIX = ROOT / "results/step_19_17_v9_factorized_matrix.json"
V1 = ROOT / "results/step_19_17_v9_factorized_analysis.json"
OUTPUT = ROOT / "results/step_19_17_v9_factorized_analysis_v2.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def corrected_outcome(row: dict) -> str:
    if row["outcome_class"] == "other_failure" and row["result"] == "FAILED - State 'release_latch' timed out after 600 steps":
        return "release_latch_timeout"
    return row["outcome_class"]


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite v9 factorized analysis v2")
    protocol = json.loads(PROTOCOL.read_text())
    matrix = json.loads(MATRIX.read_text())
    v1 = json.loads(V1.read_text())
    rows = matrix["runs"]
    corrected = [{**row, "corrected_outcome_class": corrected_outcome(row)} for row in rows]
    arms = {arm: [row for row in corrected if row["factor_arm"] == arm] for arm in ("original", "y_neutral", "roll_neutral", "both_neutral")}
    timeout_rows = [row for row in corrected if row["corrected_outcome_class"] == "release_latch_timeout"]
    corrected_valid = [
        bool(row["valid_run"] or (
            row in timeout_rows
            and row["runtime_bias_identity"]
            and row["v7_configuration_loaded"]
            and row["visual_gate_accepted"] is True
            and row["six_forbidden_contacts_zero"]
            and row["diagnostic"].get("present") is True
            and row["diagnostic"].get("outcome") == "controller_failure_before_extract"
            and row["diagnostic"].get("state") == "release_latch"
        ))
        for row in corrected
    ]
    margin = float(protocol["single_arm_advancement_gate"]["maximum_paired_wall_force_regression_n"])
    advancement = {}
    comparisons = []
    for candidate_arm in ("y_neutral", "roll_neutral"):
        candidate_rows = arms[candidate_arm]
        complete_safe = len(candidate_rows) == 3 and all(row["corrected_outcome_class"] == "diagnostic_complete_50mm" and row["safe"] for row in candidate_rows)
        no_cross = all("guide_crossing" not in row["corrected_outcome_class"] for row in candidate_rows)
        no_force_or_latch_failure = all(row["corrected_outcome_class"] not in {"extract_force_failure", "release_latch_timeout"} for row in candidate_rows)
        slip_ok = all(row["diagnostic"].get("max_grasp_slip_mm") is not None and float(row["diagnostic"]["max_grasp_slip_mm"]) <= 2.0 for row in candidate_rows)
        deltas = []
        for candidate in candidate_rows:
            original = next(row for row in arms["original"] if row["condition_id"] == candidate["condition_id"])
            comparable = original["corrected_outcome_class"] == "diagnostic_complete_50mm" and candidate["corrected_outcome_class"] == "diagnostic_complete_50mm"
            delta = None
            if comparable:
                delta = round(float(candidate["diagnostic"]["max_wall_n"]) - float(original["diagnostic"]["max_wall_n"]), 6)
                deltas.append(delta)
            comparisons.append({
                "condition_id": candidate["condition_id"],
                "candidate_arm": candidate_arm,
                "original_outcome": original["corrected_outcome_class"],
                "candidate_outcome": candidate["corrected_outcome_class"],
                "candidate_minus_original_wall_n": delta,
                "wall_comparable": comparable,
            })
        wall_ok = len(deltas) >= 2 and all(delta <= margin for delta in deltas)
        advance = complete_safe and no_cross and no_force_or_latch_failure and slip_ok and wall_ok
        advancement[candidate_arm] = {
            "diagnostic_complete_safe_3": complete_safe,
            "no_guide_crossing": no_cross,
            "no_force_or_latch_failure": no_force_or_latch_failure,
            "maximum_grasp_slip_at_most_2mm": slip_ok,
            "paired_wall_deltas_n": deltas,
            "maximum_paired_wall_regression_n": max(deltas, default=None),
            "paired_wall_regression_at_most_0_50n": wall_ok,
            "advance_to_full_task_candidate": advance,
        }
    eligible = [arm for arm, result in advancement.items() if result["advance_to_full_task_candidate"]]
    checks = {
        "protocol_hash": matrix["protocol_sha256"] == sha256(PROTOCOL),
        "matrix_complete_12": matrix["complete"] is True and len(rows) == 12,
        "v1_invalid_retained": v1["passed"] is False and v1["checks"]["matrix_interpretable"] is False,
        "exactly_one_unclassified_v1_row": sum(not row["valid_run"] for row in rows) == 1 and len(timeout_rows) == 1,
        "timeout_identity_exact": timeout_rows[0]["factor_arm"] == "y_neutral" and timeout_rows[0]["condition_id"] == "heavy_low_friction_factor",
        "corrected_valid_12": all(corrected_valid),
        "console_hashes": all(sha256(ROOT / row["console_log"]) == row["console_sha256"] for row in rows),
        "runtime_identity_12": all(row["runtime_bias_identity"] for row in rows),
        "visual_truth_contract_12": all(row["visual_gate_accepted"] is True and row["truth_isolation"] == {"inference_opened_audit_file": False, "runtime_object_pose_used": False, "projected_target_used": False} for row in rows),
        "forbidden_contacts_zero_12": all(row["six_forbidden_contacts_zero"] for row in rows),
        "original_complete_safe_3": all(row["corrected_outcome_class"] == "diagnostic_complete_50mm" and row["safe"] for row in arms["original"]),
        "both_neutral_close_crossing_3": all(row["corrected_outcome_class"] == "close_guide_crossing" for row in arms["both_neutral"]),
    }
    passed = all(checks.values())
    payload = {
        "schema": "step_19_17_v9_factorized_analysis_v2",
        "date": "2026-08-26",
        "passed": passed,
        "passed_count": sum(checks.values()),
        "check_count": len(checks),
        "classification": "interpretable_factorized_diagnostic_no_advancing_arm" if passed and not eligible else "interpretable_factorized_diagnostic_candidate_available" if passed else "invalid_factorized_diagnostic",
        "correction": {
            "v1_retained": True,
            "changed_simulation_rows": 0,
            "changed_outcome_classifications": 1,
            "from": "other_failure",
            "to": "release_latch_timeout",
            "reason": "The preregistered runner omitted an exact existing state-timeout outcome from its recognition table.",
            "effect_on_candidate_decision": "none; y_neutral still fails 3/3 completion and roll_neutral still exceeds the frozen 0.50 N paired wall-regression margin",
        },
        "checks": checks,
        "corrected_arm_outcomes": {
            arm: {
                "diagnostic_complete_50mm": sum(row["corrected_outcome_class"] == "diagnostic_complete_50mm" for row in arm_rows),
                "close_guide_crossing": sum(row["corrected_outcome_class"] == "close_guide_crossing" for row in arm_rows),
                "release_latch_timeout": sum(row["corrected_outcome_class"] == "release_latch_timeout" for row in arm_rows),
            }
            for arm, arm_rows in arms.items()
        },
        "paired_wall_comparisons": comparisons,
        "single_arm_advancement": advancement,
        "decision": {
            "eligible_full_task_candidate_arms": eligible,
            "full_task_matrix_allowed": len(eligible) == 1,
            "same_conditions_rerun_or_retune_allowed": False,
            "counts_as_step30_machine_learning_contribution": False,
        },
        "source_hashes": {"protocol": sha256(PROTOCOL), "matrix": sha256(MATRIX), "v1_analysis": sha256(V1)},
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V9_FACTORIZED_ANALYSIS_V2: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']}); eligible={eligible}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
