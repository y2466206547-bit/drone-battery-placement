#!/usr/bin/env python3
"""Exercise every Step 22.10 visual pre-entry aggregate safety-gate branch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

try:
    from tools.step_22_10_visual_preentry_gate import (
        aggregate_visual_preentry_correction,
    )
except ModuleNotFoundError:
    from step_22_10_visual_preentry_gate import (
        aggregate_visual_preentry_correction,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "results/step_22_10_visual_preentry_gate_evaluation.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def repeated(vector: list[float], count: int = 10) -> list[list[float]]:
    return [vector.copy() for _ in range(count)]


def main() -> int:
    args = parse_args()
    cases = {
        "nominal_accepted": {
            "input": repeated([0.0, -0.0012, 0.0004]),
            "expected_accepted": True,
            "expected_reason": "tracking_median_within_contact_free_limit",
        },
        "exact_3mm_boundary_accepted": {
            "input": repeated([0.0, 0.003, 0.0]),
            "expected_accepted": True,
            "expected_reason": "tracking_median_within_contact_free_limit",
        },
        "insufficient_tracking_frames_rejected": {
            "input": repeated([0.0, -0.0012, 0.0004], count=9),
            "expected_accepted": False,
            "expected_reason": "insufficient_tracking_frames",
        },
        "malformed_shape_rejected": {
            "input": [[0.0, 0.001] for _ in range(10)],
            "expected_accepted": False,
            "expected_reason": "malformed_suggestion_shape",
        },
        "nonfinite_aggregate_rejected": {
            "input": repeated([0.0, float("nan"), 0.0]),
            "expected_accepted": False,
            "expected_reason": "nonfinite_aggregate",
        },
        "axial_correction_rejected": {
            "input": repeated([0.00001, 0.001, 0.0]),
            "expected_accepted": False,
            "expected_reason": "axial_correction_forbidden",
        },
        "over_3mm_norm_rejected": {
            "input": repeated([0.0, 0.003001, 0.0]),
            "expected_accepted": False,
            "expected_reason": "aggregate_exceeds_3mm_contact_free_limit",
        },
    }

    evaluated: dict[str, object] = {}
    checks: dict[str, bool] = {}
    for name, case in cases.items():
        decision = aggregate_visual_preentry_correction(case["input"])
        accepted_matches = (
            decision["accepted"] == case["expected_accepted"]
        )
        reason_matches = decision["reason"] == case["expected_reason"]
        rejected_output_is_zero = bool(
            decision["accepted"]
            or np.allclose(
                decision["applied_control_correction_world_m"],
                np.zeros(3),
                atol=0.0,
                rtol=0.0,
            )
        )
        finite_applied_output = bool(
            np.all(
                np.isfinite(
                    decision["applied_control_correction_world_m"]
                )
            )
        )
        checks[f"{name}_accepted_matches"] = accepted_matches
        checks[f"{name}_reason_matches"] = reason_matches
        checks[f"{name}_rejected_output_is_zero"] = rejected_output_is_zero
        checks[f"{name}_applied_output_is_finite"] = finite_applied_output
        evaluated[name] = {
            "expected_accepted": case["expected_accepted"],
            "expected_reason": case["expected_reason"],
            "decision": decision,
        }

    evaluation = {
        "stage": 7,
        "step": "22.10",
        "method": "pure fail-closed aggregate safety-gate branch regression",
        "passed": all(checks.values()),
        "checks": checks,
        "cases": evaluated,
        "contract": {
            "minimum_tracking_frames": 10,
            "maximum_lateral_correction_norm_mm": 3.0,
            "axial_correction_allowed": False,
            "rejected_applied_output_world_m": [0.0, 0.0, 0.0],
        },
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_22_10_VISUAL_PREENTRY_GATE: "
        f"{'PASS' if evaluation['passed'] else 'FAIL'} "
        f"cases={len(cases)} checks={len(checks)}"
    )
    return 0 if evaluation["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
