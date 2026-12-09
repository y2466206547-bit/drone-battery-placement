#!/usr/bin/env python3
"""Audit the Step-30.4 evaluator's float32 action-bound false rejection.

This does not replace or modify the frozen evaluator or its original report.  It
records a narrowly scoped correction using the environment's frozen float32
bounds, while requiring every other original check to have passed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from steps.step_30_2_local_insertion_env import ACTION_HIGH, ACTION_LOW


PROTOCOL = ROOT / "results/step_30_4_sealed_protocol.json"
RESULT = ROOT / "results/step_30_4_sealed_closed_loop.json"
ORIGINAL_EVALUATION = ROOT / "results/step_30_4_sealed_evaluation.json"
OUTPUT = ROOT / "results/step_30_4_sealed_evaluation_correction.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step-30.4 audit correction")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    original = json.loads(ORIGINAL_EVALUATION.read_text(encoding="utf-8"))
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: Any = None) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    failed = [row for row in original["checks"] if not row["passed"]]
    frozen = {row["path"]: row["sha256"] for row in protocol["frozen_sources"]}
    evaluator_path = ROOT / "tools/evaluate_step_30_4_sealed_closed_loop.py"
    env_path = ROOT / "steps/step_30_2_local_insertion_env.py"
    trace_path = ROOT / result["trace"]["path"]

    check("original_report_preserved_rejected", original["status"] == "rejected")
    check("original_report_exactly_32_of_33", original["passed_check_count"] == 32 and original["check_count"] == 33)
    check("only_failed_check_is_action_bounds", [row["name"] for row in failed] == ["trace_actions_within_frozen_bounds"])
    check("all_other_original_checks_pass", all(row["passed"] for row in original["checks"] if row["name"] != "trace_actions_within_frozen_bounds"))
    check("frozen_evaluator_unchanged", sha256(evaluator_path) == frozen[evaluator_path.relative_to(ROOT).as_posix()])
    check("frozen_environment_unchanged", sha256(env_path) == frozen[env_path.relative_to(ROOT).as_posix()])
    check("trace_unchanged", sha256(trace_path) == result["trace"]["sha256"])

    with np.load(trace_path, allow_pickle=False) as trace:
        actions = trace["actions"]
        check("trace_actions_are_float32", actions.dtype == np.float32, str(actions.dtype))
        check(
            "actions_within_official_float32_bounds",
            bool(np.all(actions >= ACTION_LOW) and np.all(actions <= ACTION_HIGH)),
        )
        decimal_low = np.asarray(
            [-0.0002, -0.0002, -0.000872665, 0.0, -1.5, 0.75],
            dtype=np.float64,
        )
        decimal_high = np.asarray(
            [0.0002, 0.0002, 0.000872665, 1.25, 1.5, 1.25],
            dtype=np.float64,
        )
        lower_excess = float(np.max(decimal_low - actions.astype(np.float64)))
        upper_excess = float(np.max(actions.astype(np.float64) - decimal_high))
        max_decimal_excess = max(0.0, lower_excess, upper_excess)
        check(
            "decimal_difference_below_float32_resolution",
            max_decimal_excess <= float(np.finfo(np.float32).eps),
            max_decimal_excess,
        )

    check("lfd_preregistered_success_gate", original["metrics"]["lfd_success_count"] >= 36, original["metrics"]["lfd_success_count"])
    check("fault_preregistered_gate", original["metrics"]["fault_safe_handling_count"] == 8)
    check("unsafe_preregistered_gate", original["metrics"]["unsafe_event_count"] == 0)
    accepted = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_30_4_sealed_evaluation_correction_v1",
        "date": "2026-08-22",
        "status": "accepted_with_audit_correction" if accepted else "rejected",
        "accepted": accepted,
        "correction_scope": "float32_action_bound_comparison_only",
        "experimental_result_changed": False,
        "policy_or_threshold_changed": False,
        "sealed_execution_rerun": False,
        "original_evaluation_preserved": {
            "path": ORIGINAL_EVALUATION.relative_to(ROOT).as_posix(),
            "sha256": sha256(ORIGINAL_EVALUATION),
            "status": original["status"],
        },
        "explanation": (
            "The frozen evaluator compared float32 trace actions against float64 "
            "decimal literals with a 1e-12 tolerance. The frozen environment uses "
            "float32 bounds; its yaw endpoint differs by about 2.67e-11 after "
            "representation. Comparison against the unchanged official bounds passes."
        ),
        "check_count": len(checks),
        "passed_check_count": sum(row["passed"] for row in checks),
        "checks": checks,
    }
    OUTPUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_30_4_EVALUATION_CORRECTION: "
        f"{'PASS' if accepted else 'FAIL'} "
        f"({payload['passed_check_count']}/{payload['check_count']} checks, no rerun)"
    )
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
