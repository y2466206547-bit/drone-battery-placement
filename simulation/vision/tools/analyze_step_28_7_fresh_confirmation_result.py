#!/usr/bin/env python3
"""Read-only attribution of the completed Step-28.7 confirmation result."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/step_28_7_fresh_confirmation_validation.json"
OUTPUT = ROOT / "results/step_28_7_fresh_confirmation_attribution.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def correlation(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    mean_x = statistics.mean(xs)
    mean_y = statistics.mean(ys)
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    denominator = math.sqrt(
        sum((x - mean_x) ** 2 for x in xs)
        * sum((y - mean_y) ** 2 for y in ys)
    )
    return round(numerator / denominator, 6) if denominator else None


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite attribution: {OUTPUT}")
    validation: dict[str, Any] = json.loads(SOURCE.read_text(encoding="utf-8"))
    supported = [
        row for row in validation["runs"] if row["condition_class"] == "supported_joint"
    ]
    candidate = {row["condition_id"]: row for row in supported if row["arm_id"] == "late_view_fusion_candidate"}
    control = {row["condition_id"]: row for row in supported if row["arm_id"] == "terminal_old_pack_y_control"}
    case_ids = sorted(candidate.keys() & control.keys())
    rows: list[dict[str, Any]] = []
    for case_id in case_ids:
        c = candidate[case_id]
        b = control[case_id]
        cm = c["metrics"]
        bm = b["metrics"]
        arbitration = c["runtime_evidence"]["safe_bay_datum_arbitration"]
        fusion = c["runtime_evidence"]["late_view_fusion"]
        truth_y = float(cm["bay_body_translation_y_mm"])
        truth_z = float(cm["bay_body_translation_z_mm"])
        fused_y = float(fusion["fused_y_mm"])
        candidate_terminal_y = float(arbitration["old_pack_bay_datum_yz_mm"][0])
        counterfactual_terminal_error = math.hypot(candidate_terminal_y - truth_y, truth_z)
        candidate_error = float(cm["visual_preentry_true_yz_error_mm"])
        control_error = float(bm["visual_preentry_true_yz_error_mm"])
        sources = fusion["source_y_mm"]
        source_spread = max(float(value) for value in sources.values()) - min(
            float(value) for value in sources.values()
        )
        rows.append(
            {
                "condition_id": case_id,
                "candidate_error_mm": candidate_error,
                "control_error_mm": control_error,
                "paired_improvement_mm": round(control_error - candidate_error, 6),
                "truth_y_mm": truth_y,
                "truth_z_mm": truth_z,
                "candidate_fused_y_mm": fused_y,
                "candidate_terminal_y_mm": candidate_terminal_y,
                "candidate_fused_absolute_y_error_mm": round(abs(fused_y - truth_y), 6),
                "candidate_terminal_absolute_y_error_mm": round(abs(candidate_terminal_y - truth_y), 6),
                "same_run_counterfactual_terminal_error_mm": round(counterfactual_terminal_error, 6),
                "same_run_fusion_improvement_mm": round(counterfactual_terminal_error - candidate_error, 6),
                "late_view_source_spread_mm": round(source_spread, 6),
            }
        )

    paired = [row["paired_improvement_mm"] for row in rows]
    same_run = [row["same_run_fusion_improvement_mm"] for row in rows]
    candidate_errors = [row["candidate_error_mm"] for row in rows]
    source_spreads = [row["late_view_source_spread_mm"] for row in rows]
    output = {
        "schema": "step_28_7_fresh_confirmation_attribution_v1",
        "date": "2026-08-12",
        "status": "read_only_attribution_complete",
        "source_validation_sha256": sha256(SOURCE),
        "formal_result_unchanged": True,
        "formal_result_accepted": validation.get("accepted") is True,
        "paired_case_count": len(rows),
        "formal_counts": {
            "candidate_error_over_0p20_mm_count": sum(
                row["candidate_error_mm"] > 0.20 for row in rows
            ),
            "negative_paired_improvement_count": sum(value < 0.0 for value in paired),
            "positive_paired_improvement_count": sum(value > 0.0 for value in paired),
        },
        "same_candidate_run_counterfactual": {
            "definition": "replace the fused Y with that candidate run's already measured terminal old-pack Y; no simulation rerun and no control application",
            "median_fusion_improvement_mm": round(statistics.median(same_run), 6),
            "positive_improvement_count": sum(value > 0.0 for value in same_run),
            "negative_improvement_count": sum(value < 0.0 for value in same_run),
            "zero_improvement_count": sum(value == 0.0 for value in same_run),
        },
        "correlations": {
            "candidate_error_vs_late_view_source_spread": correlation(
                candidate_errors, source_spreads
            ),
            "paired_improvement_vs_same_run_fusion_improvement": correlation(
                paired, same_run
            ),
        },
        "interpretation": {
            "primary": "fixed_fusion_has_small_median_benefit_but_insufficient_tail_consistency",
            "paired_runs_include_independent_visual_realizations": True,
            "same_run_counterfactual_is_diagnostic_not_confirmation": True,
            "development_adoption_evidence_invalidated": False,
            "post_adoption_generalization_confirmed": False,
            "safety_and_reliability_confirmed_in_current_simulation_distribution": True,
        },
        "next_boundary": {
            "do_not_retune_or_reopen_step_28_7": True,
            "do_not_remove_zero_penetration_or_precontact_failure_gates": True,
            "retain_step_28_6_adopted_lock_as_development_checkpoint": True,
            "recommended_research_question": "decide whether further tail-estimator research is worth another development/confirmation cycle or close Step 28 with a negative precision conclusion",
        },
        "cases": rows,
    }
    OUTPUT.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        "STEP_28_7_ATTRIBUTION: PASS",
        f"pairs={len(rows)}",
        f"same_run_median={statistics.median(same_run):.6f}",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
