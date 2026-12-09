#!/usr/bin/env python3
"""Read-only Step-28.6 late-view fusion shadow evaluation."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VALIDATION = ROOT / "results/step_28_5_fresh_confirmation_validation.json"
PROTOCOL = ROOT / "results/step_28_5_fresh_confirmation_protocol.json"
OUTPUT = ROOT / "results/step_28_6_late_view_fusion_shadow_evaluation.json"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def p95(values: list[float]) -> float:
    ordered = sorted(values)
    rank = 0.95 * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    fraction = rank - low
    return ordered[low] * (1.0 - fraction) + ordered[high] * fraction


def summarize(rows: list[dict]) -> dict:
    errors = [row["shadow_true_yz_error_mm"] for row in rows]
    improvements = [row["shadow_paired_improvement_mm"] for row in rows]
    return {
        "condition_count": len(rows),
        "median_error_mm": round(statistics.median(errors), 6),
        "p95_error_mm": round(p95(errors), 6),
        "maximum_error_mm": round(max(errors), 6),
        "error_over_0_20_mm_count": sum(value > 0.20 for value in errors),
        "median_paired_improvement_mm": round(
            statistics.median(improvements), 6
        ),
    }


def main() -> int:
    validation = load(VALIDATION)
    protocol = load(PROTOCOL)
    factors = {
        row["condition_id"]: row["factor_values"]
        for row in protocol["conditions"]
        if row["condition_class"] == "supported_joint"
    }
    rows = []
    for run in validation["runs"]:
        if not (
            run["condition_class"] == "supported_joint"
            and run["arm_id"] == "safe_bay_datum_candidate"
        ):
            continue
        condition_id = run["condition_id"]
        inference_path = ROOT / run["terminal_anchor_evidence"]["path"]
        inference = load(inference_path)
        dense_by_label = {
            item["label"]: item
            for item in inference["step_28_4_dense_consensus"]["measurements"]
        }
        terminal = next(
            item
            for item in inference["view_measurements"]
            if item["label"] == "old_battery_pregrasp_observation"
        )
        values = {
            "old_battery_approach_stream_0240": float(
                dense_by_label["old_battery_approach_stream_0240"][
                    "lateral_estimate_mm"
                ]
            ),
            "old_battery_approach_stream_0250": float(
                dense_by_label["old_battery_approach_stream_0250"][
                    "lateral_estimate_mm"
                ]
            ),
            "old_battery_pregrasp_observation": float(
                terminal["lateral_estimate_mm"]
            ),
        }
        shadow_y = (
            0.125 * values["old_battery_approach_stream_0240"]
            + 0.250 * values["old_battery_approach_stream_0250"]
            + 0.625 * values["old_battery_pregrasp_observation"]
        )
        actual_y = float(factors[condition_id]["bay_y_mm"])
        actual_z = float(factors[condition_id]["bay_z_mm"])
        shadow_error = math.hypot(shadow_y - actual_y, actual_z)
        nominal_error = math.hypot(actual_y, actual_z)
        rows.append(
            {
                "condition_id": condition_id,
                "source_inference_path": run["terminal_anchor_evidence"]["path"],
                "source_inference_sha256": sha(inference_path),
                "source_late_view_y_mm": values,
                "shadow_fused_y_mm": round(shadow_y, 6),
                "actual_bay_yz_mm": [actual_y, actual_z],
                "shadow_true_yz_error_mm": round(shadow_error, 6),
                "nominal_control_true_yz_error_mm": round(nominal_error, 6),
                "shadow_paired_improvement_mm": round(
                    nominal_error - shadow_error, 6
                ),
                "applied_to_control": False,
            }
        )
    rows.sort(key=lambda row: row["condition_id"])
    development = rows[:32]
    held_out = rows[32:]
    overall = summarize(rows)
    result = {
        "schema": "step_28_6_late_view_fusion_shadow_evaluation_v1",
        "date": "2026-08-12",
        "status": "complete_shadow_candidate_only",
        "source_hashes": {
            "step_28_5_validation_sha256": sha(VALIDATION),
            "step_28_5_protocol_sha256": sha(PROTOCOL),
        },
        "truth_isolation": {
            "actual_bay_pose_used_by_candidate": False,
            "actual_bay_pose_used_only_for_read_only_scoring": True,
            "controller_or_raw_evidence_modified": False,
        },
        "candidate": {
            "method": "fixed_nonnegative_late_view_y_fusion",
            "weights": {
                "old_battery_approach_stream_0240": 0.125,
                "old_battery_approach_stream_0250": 0.250,
                "old_battery_pregrasp_observation": 0.625,
            },
            "visual_z_control_authority": False,
            "new_robot_motion_or_observation_hold": False,
            "changes_old_pack_grasp_or_extraction_control": False,
            "intended_authority": "new_pack_contact_free_preentry_y_only",
        },
        "development_split": summarize(development),
        "held_out_split": summarize(held_out),
        "posthoc_all_48_diagnostic": overall,
        "development_gates": {
            "all_48_source_cases_present": len(rows) == 48,
            "held_out_median_error_at_most_0_15_mm": summarize(held_out)[
                "median_error_mm"
            ]
            <= 0.15,
            "held_out_p95_error_at_most_0_20_mm": summarize(held_out)[
                "p95_error_mm"
            ]
            <= 0.20,
            "held_out_median_improvement_at_least_0_10_mm": summarize(held_out)[
                "median_paired_improvement_mm"
            ]
            >= 0.10,
            "posthoc_all_48_p95_at_most_0_20_mm": overall["p95_error_mm"]
            <= 0.20,
            "posthoc_all_48_median_improvement_at_least_0_10_mm": overall[
                "median_paired_improvement_mm"
            ]
            >= 0.10,
            "zero_control_application": all(
                row["applied_to_control"] is False for row in rows
            ),
        },
        "eligible_for_small_gpu_development": False,
        "limitations": [
            "The weights were selected after inspecting Step-28.5 and are not confirmation evidence.",
            "The held-out split is only a local anti-overfit check because all 48 cases belong to Step-28.5.",
            "GPU execution must re-run localization and physical safety on fresh development conditions.",
        ],
        "rows": rows,
    }
    result["eligible_for_small_gpu_development"] = all(
        result["development_gates"].values()
    )
    OUTPUT.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_28_6_SHADOW: "
        f"{'PASS' if result['eligible_for_small_gpu_development'] else 'FAIL'} "
        f"(held-out P95={result['held_out_split']['p95_error_mm']:.6f} mm, "
        f"all-48 P95={overall['p95_error_mm']:.6f} mm)"
    )
    return 0 if result["eligible_for_small_gpu_development"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
