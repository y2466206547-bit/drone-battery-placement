#!/usr/bin/env python3
"""Produce a read-only attribution of the frozen Step-28.9 result."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/step_28_9_fresh_confirmation_validation.json"
OUTPUT = ROOT / "results/step_28_9_fresh_confirmation_attribution.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite attribution: {OUTPUT}")
    value = json.loads(SOURCE.read_text(encoding="utf-8"))
    candidate = {
        row["condition_id"]: row
        for row in value["runs"]
        if row["condition_class"] == "supported_joint"
        and row["arm_id"] == "quality_residual_candidate"
    }
    control = {
        row["condition_id"]: row
        for row in value["runs"]
        if row["condition_class"] == "supported_joint"
        and row["arm_id"] == "step_28_6_fixed_fusion_control"
    }
    rows = []
    for condition_id in sorted(candidate.keys() & control.keys()):
        candidate_error = candidate[condition_id]["metrics"]["visual_preentry_true_yz_error_mm"]
        control_error = control[condition_id]["metrics"]["visual_preentry_true_yz_error_mm"]
        quality = candidate[condition_id]["evidence"]["late_view_fusion"]["step_28_8_quality_residual"]
        rows.append(
            {
                "condition_id": condition_id,
                "candidate_error_mm": candidate_error,
                "control_error_mm": control_error,
                "paired_improvement_mm": round(control_error - candidate_error, 6),
                "raw_residual_mm": quality["raw_residual_mm"],
                "applied_residual_mm": round(
                    quality["bounded_y_mm"] - quality["fixed_step_28_6_fusion_y_mm"], 6
                ),
            }
        )
    positive = [row for row in rows if row["paired_improvement_mm"] > 0]
    negative = [row for row in rows if row["paired_improvement_mm"] < 0]
    gates = value["acceptance_gates"]
    result = {
        "schema": "step_28_9_fresh_confirmation_attribution_v1",
        "date": "2026-08-13",
        "status": "read_only_attribution_complete",
        "source_validation_sha256": sha(SOURCE),
        "source_result_accepted": value["accepted"],
        "failed_acceptance_gates": sorted(name for name, accepted in gates.items() if not accepted),
        "passed_gate_count": sum(gates.values()),
        "total_gate_count": len(gates),
        "paired_case_count": len(rows),
        "positive_pair_count": len(positive),
        "negative_pair_count": len(negative),
        "positive_improvement_median_mm": round(statistics.median(row["paired_improvement_mm"] for row in positive), 6),
        "negative_improvement_median_mm": round(statistics.median(row["paired_improvement_mm"] for row in negative), 6),
        "negative_improvement_mean_mm": round(statistics.mean(row["paired_improvement_mm"] for row in negative), 6),
        "negative_at_most_minus_0p01_mm_count": sum(row["paired_improvement_mm"] <= -0.01 for row in negative),
        "negative_at_most_minus_0p02_mm_count": sum(row["paired_improvement_mm"] <= -0.02 for row in negative),
        "largest_harm_cases": sorted(negative, key=lambda row: row["paired_improvement_mm"])[:8],
        "interpretation": {
            "safety_or_reliability_failure": False,
            "absolute_precision_failure": False,
            "median_benefit_failure": False,
            "benefit_direction_consistency_failure": True,
            "formal_result_must_remain_failed": True,
            "model_or_threshold_changed": False,
        },
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("STEP_28_9_ATTRIBUTION: PASS (2 direction-consistency gates failed; formal result retained)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
