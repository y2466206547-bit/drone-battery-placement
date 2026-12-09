#!/usr/bin/env python3
"""Read-only causal analysis for the Step19.17-v10-R2 probe."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import statistics


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MATRIX = RESULTS / "step_19_17_v10r2_adaptive_grip_probe_matrix.json"
OUTPUT = RESULTS / "step_19_17_v10r2_adaptive_grip_probe_analysis.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("refusing to overwrite R2 analysis")
    matrix = json.loads(MATRIX.read_text())
    controls = [row for row in matrix["runs"] if row["grip_arm"] == "current_50n"]
    candidates = [row for row in matrix["runs"] if row["grip_arm"] == "adaptive_bounded"]
    candidate_logs = [(ROOT / row["console_log"]).read_text() for row in candidates]
    all_logs = [(ROOT / row["console_log"]).read_text() for row in matrix["runs"]]
    closure_pairs = []
    for text in all_logs:
        matches = re.findall(r"real friction contact: normal_left/right=([0-9.]+)/([0-9.]+) N", text)
        if matches:
            closure_pairs.append(tuple(float(value) for value in matches[-1]))
    pairs = matrix["aggregate"]["paired_effects"]
    burden_reductions = [row["excess_impulse_reduction_fraction"] for row in pairs]
    peak_deltas = [row["adaptive_minus_current_peak_wall_n"] for row in pairs]
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("matrix_complete_interpretable", matrix["complete"] and matrix["interpretable"])
    check("six_valid_rows", matrix["aggregate"]["valid_run_count"] == 6)
    check("exact_pairs", matrix["aggregate"]["exact_pairs"])
    check("no_early_handoff_six_of_six", matrix["r2_timing_identity_gates"]["no_early_235n_handoff_6_of_6"])
    check("fixed_command_50n_three_of_three", matrix["r2_timing_identity_gates"]["fixed_arm_remains_50n_3_of_3"])
    check("candidate_updates_two_of_three", matrix["aggregate"]["adaptive_reduction_executed"] == 2)
    check("negative_and_heavy_reach_35n", sum(row["diagnostic"]["min_commanded_force_n"] == 35.0 for row in candidates) == 2)
    check("positive_slip_recovery_without_force_change", sum(row["diagnostic"]["recoveries"] == 1 and row["diagnostic"]["runtime_drive_updates"] == 0 for row in candidates) == 1)
    check("candidate_safe_only_two_of_three", matrix["aggregate"]["adaptive_safe_50mm"] == 2)
    check("control_safe_only_two_of_three", matrix["aggregate"]["current_safe_50mm"] == 2)
    check("negative_pair_both_force_fail", sum(row["condition_id"] == "negative_y_r2" and row["outcome_class"] == "extract_force_failure" for row in matrix["runs"]) == 2)
    check("slip_gate_passes", matrix["aggregate"]["maximum_adaptive_slip_mm"] <= 1.2)
    check("all_paired_peak_deltas_negative", len(peak_deltas) == 3 and all(value < 0.0 for value in peak_deltas))
    check("median_burden_reduction_exceeds_5pct", statistics.median(burden_reductions) >= 0.05)
    check("zero_treatment_positive_pair_also_improves", any(row["condition_id"] == "positive_y_r2" and row["excess_impulse_reduction_fraction"] >= 0.30 for row in pairs) and any(row["condition_id"] == "positive_y_r2" and row["diagnostic"]["reductions"] == 0 for row in candidates))
    check("closure_normals_are_drive_scale", len(closure_pairs) == 6 and max(max(pair) for pair in closure_pairs) < 25.0)
    check("dynamic_line_projection_exceeds_drive_scale", min(row["diagnostic"]["mean_pad_normal_sum_n"] for row in matrix["runs"]) > 200.0)
    diagnostic_text = (ROOT / "tools/step_19_17_v10_adaptive_grip_diagnostic.py").read_text()
    check("dynamic_metric_uses_pad_position_line", "pad_axis = right_position - left_position" in diagnostic_text)
    check("candidate_not_eligible", not matrix["candidate_probe_eligible"])
    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_19_17_v10r2_adaptive_grip_probe_analysis_v1",
        "date": "2026-08-26",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "classification": "complete_negative_with_directional_wall_load_signal_and_invalid_dynamic_normal_proxy",
        "timing_conclusion": "The shared 15 mm late-transfer repair worked: no run handed off to 235 N within the first 50 mm, fixed arms retained a 50 N command, and two adaptive arms physically updated both USD drives down to 35 N.",
        "safety_conclusion": "Adaptive grip alone did not meet the 3/3 safety gate. The matched negative-Y arms both stopped on the unchanged sustained wall-force gate, including the candidate after reaching 35 N.",
        "effect_signal": {
            "paired_peak_wall_deltas_n": peak_deltas,
            "paired_excess_wall_burden_reduction_fractions": burden_reductions,
            "median_excess_wall_burden_reduction_fraction": statistics.median(burden_reductions),
            "causal_boundary": "All peak deltas are favorable, but the positive-Y candidate showed a large favorable difference while executing zero force reduction. The six-run paired variation therefore prevents attributing the full difference to adaptive force.",
        },
        "force_observation_semantics": {
            "closure_left_right_normal_pairs_n": closure_pairs,
            "dynamic_line_projected_mean_range_n": [
                min(row["diagnostic"]["mean_pad_normal_sum_n"] for row in matrix["runs"]),
                max(row["diagnostic"]["mean_pad_normal_sum_n"] for row in matrix["runs"]),
            ],
            "problem": "The dynamic diagnostic projects contact reaction onto the instantaneous line between pad centers. During constrained extraction that line is not an audited local jaw-normal axis, so the approximately 210 N value cannot be interpreted as pure clamp normal or used to reject the verified USD drive updates.",
        },
        "advancement": {
            "eligible": False,
            "full_task_matrix_opened": False,
            "next_direction_gate": "Before another force controller, instrument each pad's local orientation, prismatic position/limit state, drive target/maxForce and full contact vector in a measurement-only force-authority diagnostic. Adaptive force alone is not eligible for full-task testing from R2.",
        },
        "matrix_sha256": sha256(MATRIX),
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V10R2_ANALYSIS: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

