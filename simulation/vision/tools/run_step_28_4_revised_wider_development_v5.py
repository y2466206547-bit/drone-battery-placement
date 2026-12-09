#!/usr/bin/env python3
"""Launch revised-v5 matrix with both frozen seating completion paths."""

from __future__ import annotations

from pathlib import Path

import run_step_28_4_revised_wider_development as runner


ROOT = Path(__file__).resolve().parents[1]
runner.CANDIDATE = ROOT / "steps/experiments/step_28_4_reliability_candidate_v5.py"
runner.PROTOCOL = ROOT / "results/step_28_4_revised_wider_development_protocol_v5.json"
runner.AUDIT = ROOT / "results/step_28_4_revised_wider_development_protocol_audit_v5.json"
runner.RAW_ROOT = ROOT / "results/development_archive/step_28_4_revised_wider_development_v5_raw"
runner.SUMMARY = ROOT / "results/step_28_4_revised_wider_development_validation_v5.json"

_frozen_extend_evaluation = runner.extend_evaluation


def _evaluate_both_frozen_seat_paths(condition, result, text, timed_out, output):
    evaluation, _ = _frozen_extend_evaluation(
        condition, result, text, timed_out, output
    )
    if condition["condition_class"] == "supported_joint":
        mode = evaluation["metrics"].get("insertion_completion_mode")
        steps = float(evaluation["metrics"].get("contact_qualified_seat_steps", 0.0))
        evaluation["gates"].pop("contact_qualification_complete", None)
        evaluation["gates"]["frozen_seat_completion_path_satisfied"] = bool(
            mode == "force_band" or (
                mode == "contact_qualified_geometry" and steps >= 30.0
            )
        )
    return evaluation, all(evaluation["gates"].values())


runner.extend_evaluation = _evaluate_both_frozen_seat_paths


if __name__ == "__main__":
    raise SystemExit(runner.main())
