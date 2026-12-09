#!/usr/bin/env python3
"""Analyze the Step19.17-v8 original/neutral mechanical-bias pair."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_19_17_v8_bias_pair_protocol.json"
MATRIX = ROOT / "results/step_19_17_v8_bias_pair_matrix.json"
OUTPUT = ROOT / "results/step_19_17_v8_bias_pair_analysis.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite v8 bias-pair analysis")
    protocol = json.loads(PROTOCOL.read_text())
    matrix = json.loads(MATRIX.read_text())
    rows = matrix["runs"]
    original = [row for row in rows if row["bias_arm"] == "original_bias"]
    neutral = [row for row in rows if row["bias_arm"] == "neutral_bias"]
    contacts = [contact for row in neutral for contact in row["contacts"]]
    exact_pairs = True
    paired_effects = []
    for condition in {row["condition_id"] for row in rows}:
        left = next((row for row in original if row["condition_id"] == condition), None)
        right = next((row for row in neutral if row["condition_id"] == condition), None)
        exact_pairs = exact_pairs and left is not None and right is not None and left["seed"] == right["seed"] and left["arguments"] == right["arguments"]
        if left is not None and right is not None:
            left_wall = left["causal_metrics"]["maximum_observed_wall_force_n"]
            right_wall = right["causal_metrics"]["maximum_observed_wall_force_n"]
            paired_effects.append({
                "condition_id": condition,
                "original_result": left["result"],
                "neutral_result": right["result"],
                "original_old_extraction_completed": left["causal_metrics"]["old_extraction_completed"],
                "neutral_old_extraction_completed": right["causal_metrics"]["old_extraction_completed"],
                "original_peak_wall_n": left_wall,
                "neutral_peak_wall_n": right_wall,
                "neutral_minus_original_peak_wall_n": None if left_wall is None or right_wall is None else round(float(right_wall) - float(left_wall), 6),
            })
    checks = {
        "protocol_hash": matrix["protocol_sha256"] == sha256(PROTOCOL),
        "complete_6": len(rows) == 6 and matrix["complete"],
        "exact_matched_pairs": exact_pairs,
        "console_hashes": all(sha256(ROOT / row["console_log"]) == row["console_sha256"] for row in rows),
        "v7_controller_6": len(rows) == 6 and all(row["causal_metrics"]["v7_controller_present"] for row in rows),
        "neutral_marker_isolated": len(neutral) == 3 and all(row["causal_metrics"]["v8_neutral_marker_present"] for row in neutral) and all(not row["causal_metrics"]["v8_neutral_marker_present"] for row in original),
        "neutral_success_3": len(neutral) == 3 and all(row["result"] == "SUCCESS" for row in neutral),
        "neutral_valid_3": len(neutral) == 3 and all(row["valid_run"] for row in neutral),
        "neutral_safe_3": len(neutral) == 3 and all(row["safe"] for row in neutral),
        "neutral_slip_at_most_2mm": len(neutral) == 3 and all("max_grasp_slip_mm" in row["metrics"] and float(row["metrics"]["max_grasp_slip_mm"]) <= 2.0 for row in neutral),
        "neutral_contact_gap_valid": len(contacts) == 6 and all(abs(float(row["signed_total_aperture_gap_mm"])) <= 0.20 for row in contacts),
        "neutral_no_latch_timeout": all(not row["causal_metrics"]["release_latch_timeout"] for row in neutral),
        "neutral_no_guide_crossing": all(not row["causal_metrics"]["guide_crossing"] for row in neutral),
        "neutral_transport_3": len(neutral) == 3 and all(row["causal_metrics"]["new_transport_margin_executed"] for row in neutral),
        "neutral_wall_not_worse_each_pair": matrix["aggregate"]["neutral_peak_wall_not_greater_than_matched_original"],
        "prior_v7_matrix_unchanged": next(row["sha256"] for row in protocol["frozen_inputs"] if row["path"] == "results/step_19_17_v7_probe_matrix.json") == sha256(ROOT / "results/step_19_17_v7_probe_matrix.json"),
    }
    passed = all(checks.values())
    payload = {
        "schema": "step_19_17_v8_bias_pair_analysis_v1",
        "date": "2026-08-26",
        "passed": passed,
        "passed_count": sum(checks.values()),
        "check_count": len(checks),
        "classification": "neutral_combined_bias_candidate_accepted" if passed else "complete_negative_or_insufficient_v8_pair",
        "checks": checks,
        "aggregate": matrix["aggregate"],
        "paired_effects": paired_effects,
        "interpretation_boundary": "The paired contrast identifies only the combined Y/roll neutralization effect; it cannot attribute effect to either bias individually.",
        "decision": {
            "neutral_bias_adopted_for_development": passed,
            "full_paired_reliability_matrix_allowed": passed,
            "same_conditions_rerun_or_retune_allowed": False,
            "counts_as_step30_machine_learning_contribution": False,
        },
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(
        f"STEP_19_17_V8_BIAS_PAIR_ANALYSIS: "
        f"{'PASS' if passed else 'COMPLETE_NEGATIVE'} ({payload['passed_count']}/{payload['check_count']} gates)"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
