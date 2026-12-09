#!/usr/bin/env python3
"""Read-only attribution of the frozen Step-28.5 paired-confirmation failure."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VALIDATION = ROOT / "results/step_28_5_fresh_confirmation_validation.json"
PROTOCOL = ROOT / "results/step_28_5_fresh_confirmation_protocol.json"
OUTPUT = ROOT / "results/step_28_5_tail_failure_attribution.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def correlation(xs: list[float], ys: list[float]) -> float:
    mean_x = statistics.mean(xs)
    mean_y = statistics.mean(ys)
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    denominator = math.sqrt(
        sum((x - mean_x) ** 2 for x in xs)
        * sum((y - mean_y) ** 2 for y in ys)
    )
    return numerator / denominator


def rounded(value: float) -> float:
    return round(value, 6)


def main() -> int:
    validation = json.loads(VALIDATION.read_text(encoding="utf-8"))
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if validation.get("complete") is not True or len(validation.get("runs", [])) != 128:
        raise RuntimeError("Step 28.5 must be complete before attribution")

    factors = {
        item["condition_id"]: item["factor_values"]
        for item in protocol["conditions"]
        if item["condition_class"] == "supported_joint"
    }
    paired: dict[str, dict[str, dict]] = {}
    for run in validation["runs"]:
        if run["condition_class"] == "supported_joint":
            paired.setdefault(run["condition_id"], {})[run["arm_id"]] = run

    rows = []
    for condition_id in sorted(paired):
        candidate = paired[condition_id]["safe_bay_datum_candidate"]
        control = paired[condition_id]["old_safe_nominal_preentry_control"]
        arbitration = candidate["runtime_evidence"]["safe_bay_datum_arbitration"]
        actual_y = float(factors[condition_id]["bay_y_mm"])
        old_y = float(arbitration["old_pack_bay_datum_yz_mm"][0])
        empty_y = float(arbitration["empty_bay_candidate_yz_mm"][0])
        candidate_error = float(
            candidate["metrics"]["visual_preentry_true_yz_error_mm"]
        )
        control_error = float(control["metrics"]["visual_preentry_true_yz_error_mm"])
        rows.append(
            {
                "condition_id": condition_id,
                "actual_bay_y_mm": actual_y,
                "old_pack_visual_y_mm": old_y,
                "empty_bay_visual_y_mm": empty_y,
                "old_pack_absolute_datum_error_mm": abs(old_y - actual_y),
                "empty_bay_absolute_datum_error_mm": abs(empty_y - actual_y),
                "empty_old_y_disagreement_mm": float(
                    arbitration["empty_old_y_disagreement_mm"]
                ),
                "candidate_preentry_error_mm": candidate_error,
                "control_preentry_error_mm": control_error,
                "paired_improvement_mm": control_error - candidate_error,
            }
        )

    tail_rows = sorted(
        (row for row in rows if row["candidate_preentry_error_mm"] > 0.20),
        key=lambda row: row["candidate_preentry_error_mm"],
        reverse=True,
    )
    negative_rows = sorted(
        (row for row in rows if row["paired_improvement_mm"] < 0.0),
        key=lambda row: row["paired_improvement_mm"],
    )
    result = {
        "schema": "step_28_5_tail_failure_attribution_v1",
        "date": "2026-08-12",
        "status": "complete_read_only_attribution",
        "source_hashes": {
            "validation_sha256": sha256(VALIDATION),
            "protocol_sha256": sha256(PROTOCOL),
        },
        "frozen_result_reproduced": {
            "supported_pair_count": len(rows),
            "candidate_error_over_0_20_mm_count": len(tail_rows),
            "paired_improvement_below_0_10_mm_count": sum(
                row["paired_improvement_mm"] < 0.10 for row in rows
            ),
            "negative_paired_improvement_count": len(negative_rows),
        },
        "correlations": {
            "candidate_error_vs_old_pack_absolute_datum_error": rounded(
                correlation(
                    [row["candidate_preentry_error_mm"] for row in rows],
                    [row["old_pack_absolute_datum_error_mm"] for row in rows],
                )
            ),
            "candidate_error_vs_empty_bay_absolute_datum_error": rounded(
                correlation(
                    [row["candidate_preentry_error_mm"] for row in rows],
                    [row["empty_bay_absolute_datum_error_mm"] for row in rows],
                )
            ),
            "actual_bay_y_vs_old_pack_visual_y": rounded(
                correlation(
                    [row["actual_bay_y_mm"] for row in rows],
                    [row["old_pack_visual_y_mm"] for row in rows],
                )
            ),
            "actual_bay_y_vs_empty_bay_visual_y": rounded(
                correlation(
                    [row["actual_bay_y_mm"] for row in rows],
                    [row["empty_bay_visual_y_mm"] for row in rows],
                )
            ),
        },
        "tail_conditions": tail_rows,
        "negative_improvement_conditions": negative_rows,
        "attribution": {
            "primary": "old_pack_visual_y_datum_tail_error",
            "evidence": (
                "Candidate error is strongly associated with absolute error of the "
                "old-pack visual Y proxy; the accepted consistency gate bounds "
                "old/empty disagreement but does not bound proxy error against the bay datum."
            ),
            "not_attributed_to": [
                "swap_success_or_release_reliability",
                "collision_or_penetration",
                "calibration_fault_fail_closed_behavior",
            ],
        },
        "next_experiment_boundary": {
            "step": "28.6",
            "allowed": (
                "read-only/shadow robust fusion or selection of already captured old-pack "
                "and empty-bay wrist observations, followed by a separately frozen GPU matrix"
            ),
            "forbidden": [
                "new_arm_motion_or_observation_hold",
                "contact_phase_vision",
                "threshold_relaxation",
                "reuse_of_step_28_5_runs_as_confirmation",
                "overwriting_step_28_5_negative_evidence",
            ],
        },
    }
    OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        "STEP_28_5_ATTRIBUTION: PASS "
        f"({len(tail_rows)} tail cases, {len(negative_rows)} negative-improvement cases)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
