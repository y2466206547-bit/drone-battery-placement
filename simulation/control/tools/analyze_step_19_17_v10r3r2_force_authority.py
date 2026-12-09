#!/usr/bin/env python3
"""Read-only interpretation of frozen Step19.17-v10 R3/R3-R1/R3-R2 evidence."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MATRIX = RESULTS / "step_19_17_v10r3r2_force_authority_matrix.json"
OUTPUT = RESULTS / "step_19_17_v10r3r2_force_authority_analysis.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def linear_fit(xs: list[float], ys: list[float]) -> tuple[float, float, float]:
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    denominator = sum((value - x_mean) ** 2 for value in xs)
    slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denominator
    intercept = y_mean - slope * x_mean
    residual = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(xs, ys))
    total = sum((y - y_mean) ** 2 for y in ys)
    return slope, intercept, 1.0 - residual / total


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("R3-R2 read-only analysis is already frozen")
    matrix = json.loads(MATRIX.read_text())
    if len(matrix.get("runs", [])) != 3:
        raise RuntimeError("R3-R2 matrix is not complete")
    for row in matrix["runs"]:
        console = ROOT / row["console_log"]
        if not console.is_file() or sha256(console) != row["console_sha256"]:
            raise RuntimeError(f"R3-R2 console changed: {row['case_id']}")

    completed = [row for row in matrix["runs"] if row["outcome_class"] == "measurement_complete"]
    failed = [row for row in matrix["runs"] if row["outcome_class"] != "measurement_complete"]
    xs: list[float] = []
    ys: list[float] = []
    ratios: list[float] = []
    plateau_count = 0
    drive_exact_count = 0
    maximum_axis_angle = 0.0
    aperture_changes = []
    per_run = []
    for row in matrix["runs"]:
        plateaus = row["plateaus"]
        plateau_count += len(plateaus)
        drive_exact_count += sum(item["drive_readback_exact"] for item in plateaus)
        for item in plateaus:
            maximum_axis_angle = max(
                maximum_axis_angle,
                float(item["left_axis_line_angle_max_deg"]),
                float(item["right_axis_line_angle_max_deg"]),
            )
            if int(item["stage"]) <= 3:
                xs.append(float(item["force_n"]))
                ys.append(float(item["local_normal_total_median_n"]))
                ratios.append(float(item["local_normal_total_median_n"]) / float(item["force_n"]))
        if len(plateaus) >= 4:
            aperture_changes.append(
                float(plateaus[3]["aperture_median_mm"])
                - float(plateaus[0]["aperture_median_mm"])
            )
        per_run.append({
            "case_id": row["case_id"],
            "outcome_class": row["outcome_class"],
            "completed_plateaus": len(plateaus),
            "force_sequence_n": [item["force_n"] for item in plateaus],
            "local_normal_total_sequence_n": [item["local_normal_total_median_n"] for item in plateaus],
            "maximum_plateau_slip_mm": max((float(item["max_slip_mm"]) for item in plateaus), default=None),
            "final_maximum_slip_mm": row["final"].get("max_grasp_slip_mm"),
            "drive_readback_exact": all(item["drive_readback_exact"] for item in plateaus),
            "safe": row["safe"],
            "result": row["result"],
        })
    slope, intercept, r_squared = linear_fit(xs, ys)
    strict_three_of_three = bool(matrix.get("interpretable"))
    force_response_replicated = bool(
        len(completed) == 2
        and all(
            row["force_authority_supported"]
            for row in matrix["aggregate"]["per_run_force_authority"][:2]
        )
        and len(failed) == 1
        and len(failed[0]["plateaus"]) == 3
        and all(item["drive_readback_exact"] for item in failed[0]["plateaus"])
    )
    failure_text = failed[0]["result"] if failed else "none"
    payload = {
        "schema": "step_19_17_v10r3r2_force_authority_analysis_v1",
        "date": "2026-08-26",
        "classification": "partial_valid_force_authority_established_but_35n_robustness_not_established",
        "source_matrix": MATRIX.relative_to(ROOT).as_posix(),
        "source_matrix_sha256": sha256(MATRIX),
        "strict_pre_registered_three_of_three_interpretable": strict_three_of_three,
        "strict_candidate_eligible": False,
        "completed_valid_safe_runs": len(completed),
        "failed_closed_runs": len(failed),
        "observed_plateaus": plateau_count,
        "planned_plateaus": 15,
        "exact_drive_readback_plateaus": drive_exact_count,
        "force_response_replicated_across_all_observed_plateaus": force_response_replicated,
        "descending_force_response_fit": {
            "sample_count": len(xs),
            "local_normal_total_per_commanded_force_slope": round(slope, 8),
            "intercept_n": round(intercept, 8),
            "r_squared": round(r_squared, 8),
            "minimum_observed_local_normal_to_command_ratio": round(min(ratios), 8),
            "maximum_observed_local_normal_to_command_ratio": round(max(ratios), 8),
        },
        "maximum_local_axis_to_center_line_angle_deg": round(maximum_axis_angle, 6),
        "mean_50n_to_35n_aperture_increase_mm_in_complete_runs": round(sum(aperture_changes) / len(aperture_changes), 6),
        "failed_condition": {
            "case_id": failed[0]["case_id"] if failed else None,
            "completed_force_plateaus_n": [item["force_n"] for item in failed[0]["plateaus"]] if failed else [],
            "maximum_completed_plateau_slip_mm": max(float(item["max_slip_mm"]) for item in failed[0]["plateaus"]) if failed else None,
            "final_slip_mm": failed[0]["final"].get("max_grasp_slip_mm") if failed else None,
            "failure": failure_text,
        },
        "per_run": per_run,
        "causal_interpretation": {
            "r2_approximately_210n_was_axis_projection_error": False,
            "r2_approximately_210n_root_cause": "Step19.16 235 N per-extract override reached physics; the audited local axes and old centre line are coincident within 0.005 deg",
            "post_parent_force_command_controls_contact_normal": True,
            "open_loop_35n_is_robust_across_three_conditions": False,
            "one_mm_slip_recovery_is_relevant": True,
        },
        "direction_gate": {
            "open_full_task_now": False,
            "tune_from_same_conditions": False,
            "recommended_controller_repair": "retain post-parent force authority and make the frozen 1 mm slip-recovery latch pre-empt further force reduction; do not accept a fixed 35 N floor as robust",
            "step30_status": "unchanged; this remains Step19 physical integration and adds no AI result",
        },
    }
    if not math.isclose(payload["descending_force_response_fit"]["r_squared"], 1.0, abs_tol=0.01):
        raise RuntimeError("R3-R2 observed force response is not sufficiently linear for the stated classification")
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(
        "STEP_19_17_V10R3R2_ANALYSIS: PASS; "
        f"valid_safe={len(completed)}/3, observed_plateaus={plateau_count}/15, "
        f"slope={slope:.6f}, r2={r_squared:.8f}, candidate_eligible=False"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
