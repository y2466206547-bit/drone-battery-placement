#!/usr/bin/env python3
"""Analyze Step19.17-v9 four-arm Y/roll factorized diagnostic results."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_19_17_v9_factorized_protocol.json"
MATRIX = ROOT / "results/step_19_17_v9_factorized_matrix.json"
OUTPUT = ROOT / "results/step_19_17_v9_factorized_analysis.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite v9 factorized analysis")
    protocol = json.loads(PROTOCOL.read_text())
    matrix = json.loads(MATRIX.read_text())
    rows = matrix["runs"]
    conditions = sorted({row["condition_id"] for row in rows})
    arm_rows = {arm: [row for row in rows if row["factor_arm"] == arm] for arm in ("original", "y_neutral", "roll_neutral", "both_neutral")}
    checks = {
        "protocol_hash": matrix["protocol_sha256"] == sha256(PROTOCOL),
        "complete_12": len(rows) == 12 and matrix["complete"],
        "matrix_interpretable": matrix["interpretable"],
        "console_hashes": all(sha256(ROOT / row["console_log"]) == row["console_sha256"] for row in rows),
        "runtime_bias_identity_12": all(row["runtime_bias_identity"] for row in rows),
        "v7_loaded_12": all(row["v7_configuration_loaded"] for row in rows),
        "visual_gate_accepted_12": all(row["visual_gate_accepted"] is True for row in rows),
        "forbidden_contacts_zero_12": all(row["six_forbidden_contacts_zero"] for row in rows),
        "original_reaches_50mm_at_least_2": sum(row["outcome_class"] == "diagnostic_complete_50mm" for row in arm_rows["original"]) >= 2,
        "v8_manifest_unchanged": next(row["sha256"] for row in protocol["frozen_inputs"] if row["path"] == "results/step_19_17_v8_result_manifest.json") == sha256(ROOT / "results/step_19_17_v8_result_manifest.json"),
    }
    comparisons = []
    advancement = {}
    margin = float(protocol["single_arm_advancement_gate"]["maximum_paired_wall_force_regression_n"])
    for candidate_arm in ("y_neutral", "roll_neutral"):
        complete_safe = all(row["outcome_class"] == "diagnostic_complete_50mm" and row["safe"] for row in arm_rows[candidate_arm]) and len(arm_rows[candidate_arm]) == 3
        no_cross = all("guide_crossing" not in row["outcome_class"] for row in arm_rows[candidate_arm])
        no_force_failure = all(row["outcome_class"] != "extract_force_failure" for row in arm_rows[candidate_arm])
        slip_ok = all(row["diagnostic"].get("max_grasp_slip_mm") is not None and float(row["diagnostic"]["max_grasp_slip_mm"]) <= 2.0 for row in arm_rows[candidate_arm])
        deltas = []
        comparable_count = 0
        for condition in conditions:
            original = next(row for row in arm_rows["original"] if row["condition_id"] == condition)
            candidate = next(row for row in arm_rows[candidate_arm] if row["condition_id"] == condition)
            original_wall = original["diagnostic"].get("max_wall_n")
            candidate_wall = candidate["diagnostic"].get("max_wall_n")
            delta = None
            comparable = original["outcome_class"] == "diagnostic_complete_50mm" and candidate["outcome_class"] == "diagnostic_complete_50mm" and original_wall is not None and candidate_wall is not None
            if comparable:
                comparable_count += 1
                delta = round(float(candidate_wall) - float(original_wall), 6)
                deltas.append(delta)
            comparisons.append({
                "condition_id": condition,
                "candidate_arm": candidate_arm,
                "original_outcome": original["outcome_class"],
                "candidate_outcome": candidate["outcome_class"],
                "original_max_wall_n": original_wall,
                "candidate_max_wall_n": candidate_wall,
                "candidate_minus_original_wall_n": delta,
                "wall_comparable": comparable,
            })
        wall_ok = comparable_count >= 2 and all(delta <= margin for delta in deltas)
        advance = complete_safe and no_cross and no_force_failure and slip_ok and wall_ok
        advancement[candidate_arm] = {
            "diagnostic_complete_safe_3": complete_safe,
            "no_guide_crossing": no_cross,
            "no_sustained_force_failure": no_force_failure,
            "maximum_grasp_slip_at_most_2mm": slip_ok,
            "paired_wall_comparable_count": comparable_count,
            "paired_wall_deltas_n": deltas,
            "paired_wall_regression_at_most_0_50n": wall_ok,
            "advance_to_full_task_candidate": advance,
        }
    eligible = [arm for arm, result in advancement.items() if result["advance_to_full_task_candidate"]]
    y_close_effect = {
        "original_close_crossings": sum(row["outcome_class"] == "close_guide_crossing" for row in arm_rows["original"]),
        "y_neutral_close_crossings": sum(row["outcome_class"] == "close_guide_crossing" for row in arm_rows["y_neutral"]),
    }
    roll_close_effect = {
        "original_close_crossings": y_close_effect["original_close_crossings"],
        "roll_neutral_close_crossings": sum(row["outcome_class"] == "close_guide_crossing" for row in arm_rows["roll_neutral"]),
    }
    passed = all(checks.values())
    payload = {
        "schema": "step_19_17_v9_factorized_analysis_v1",
        "date": "2026-08-26",
        "passed": passed,
        "passed_count": sum(checks.values()),
        "check_count": len(checks),
        "classification": "interpretable_factorized_diagnostic" if passed else "invalid_or_incomplete_factorized_diagnostic",
        "checks": checks,
        "aggregate": matrix["aggregate"],
        "factor_effects": {"y_neutral_close_effect": y_close_effect, "roll_neutral_close_effect": roll_close_effect},
        "paired_wall_comparisons": comparisons,
        "single_arm_advancement": advancement,
        "decision": {
            "eligible_full_task_candidate_arms": eligible,
            "full_task_matrix_allowed": len(eligible) == 1,
            "ambiguous_multiple_candidates": len(eligible) > 1,
            "no_candidate_passed": len(eligible) == 0,
            "same_conditions_rerun_or_retune_allowed": False,
            "counts_as_step30_machine_learning_contribution": False,
        },
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(
        f"STEP_19_17_V9_FACTORIZED_ANALYSIS: "
        f"{'PASS' if passed else 'INVALID'} ({payload['passed_count']}/{payload['check_count']} integrity gates); "
        f"eligible={eligible}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
