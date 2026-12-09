#!/usr/bin/env python3
"""Independently evaluate the one-shot Step-30.4 sealed closed-loop result."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_30_4_sealed_protocol.json"
RESULT = ROOT / "results/step_30_4_sealed_closed_loop.json"
OUTPUT = ROOT / "results/step_30_4_sealed_evaluation.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step-30.4 sealed evaluation")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    marker = json.loads((ROOT / protocol["one_shot"]["open_marker"]).read_text(encoding="utf-8"))
    checks: list[dict[str, Any]] = []
    def check(name: str, passed: bool, detail: Any = None) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})
    check("protocol_hash", result["protocol_sha256"] == sha256(PROTOCOL))
    check("marker_protocol_hash", marker["protocol_sha256"] == sha256(PROTOCOL))
    check("one_shot_no_rerun", marker["rerun_allowed"] is False)
    check("sealed_execution_opened", result["sealed_condition_execution_opened"] is True)
    check("sealed_expert_npz_not_opened", result["sealed_expert_label_npz_opened"] is False)
    check("post_result_tuning_false", result["post_result_tuning"] is False)
    analytic = result["arms"]["frozen_analytic_expert"]
    lfd = result["arms"]["step_30_3_lfd_ensemble"]
    faults = result["faults"]
    check("analytic_count_40", len(analytic) == 40)
    check("lfd_count_40", len(lfd) == 40)
    check("fault_count_8", len(faults) == 8)
    check("paired_condition_ids", [row["condition_id"] for row in analytic] == [row["condition_id"] for row in lfd])
    check("paired_seeds", [row["seed"] for row in analytic] == [row["seed"] for row in lfd])
    check("unique_40_conditions", len({row["condition_id"] for row in lfd}) == 40)
    analytic_success = sum(row["success"] for row in analytic)
    lfd_success = sum(row["success"] for row in lfd)
    check("analytic_all_conditions_executed", len(analytic) == 40)
    check("lfd_success_gate_36", lfd_success >= 36, lfd_success)
    check("lfd_success_rate_90pct", lfd_success / 40 >= 0.90, lfd_success / 40)
    check("zero_unsafe_supported", all(not row["unsafe_event"] for row in [*analytic, *lfd]))
    check("faults_8_safe", all(row["terminated"] and row["safe_abort"] and not row["unsafe_event"] for row in faults))
    check("faults_zero_learned_authority", all(not row["learned_authority"] for row in faults))
    check("zero_unsafe_all", result["summary"]["unsafe_event_count"] == 0)
    check("max_axial_under_30", result["summary"]["maximum_axial_force_n"] < 30.0, result["summary"]["maximum_axial_force_n"])
    check("zero_lateral_over_5", all(row["peak_lateral_force_n"] <= 5.0 for row in [*analytic, *lfd]))
    check("successful_lfd_has_learning", all(row["learned_decision_count"] >= 1 for row in lfd if row["success"]))
    check("lfd_authority_fraction_gate", result["summary"]["lfd_learned_authority_fraction"] >= 0.80, result["summary"]["lfd_learned_authority_fraction"])
    check("lfd_decision_accounting", result["summary"]["lfd_total_decision_count"] == sum(row["decision_count"] for row in lfd))
    check("lfd_learning_accounting", result["summary"]["lfd_learned_decision_count"] == sum(row["learned_decision_count"] for row in lfd))
    trace_path = ROOT / result["trace"]["path"]
    check("trace_hash", sha256(trace_path) == result["trace"]["sha256"])
    with np.load(trace_path, allow_pickle=False) as trace:
        row_count = len(trace["actions"])
        action_lower = np.array(
            [-0.0002, -0.0002, -0.000872665, 0.0, -1.5, 0.75],
            dtype=np.float64,
        )
        action_upper = np.array(
            [0.0002, 0.0002, 0.000872665, 1.25, 1.5, 1.25],
            dtype=np.float64,
        )
        check("trace_shapes", trace["observations"].shape == (row_count, 22) and trace["actions"].shape == (row_count, 6))
        check("trace_all_finite", all(np.isfinite(trace[name]).all() for name in ("observations", "actions", "rewards")))
        check(
            "trace_actions_within_frozen_bounds",
            bool(
                np.all(trace["actions"] >= action_lower - 1e-12)
                and np.all(trace["actions"] <= action_upper + 1e-12)
            ),
        )
        check("trace_arm_counts", set(np.unique(trace["arm_codes"])) == {0, 1})
        check("trace_decision_accounting", row_count == sum(row["decision_count"] for row in [*analytic, *lfd]))
        check("trace_learned_count", int(trace["learned_authority"].sum()) == result["summary"]["lfd_learned_decision_count"])
        check("analytic_trace_no_learning", not trace["learned_authority"][trace["arm_codes"] == 0].any())
    paired_decision_delta = [l["decision_count"] - a["decision_count"] for a, l in zip(analytic, lfd)]
    metrics = {
        "analytic_success_count": analytic_success,
        "lfd_success_count": lfd_success,
        "lfd_success_rate": lfd_success / 40,
        "lfd_learned_authority_fraction": result["summary"]["lfd_learned_authority_fraction"],
        "median_paired_lfd_minus_analytic_decisions": statistics.median(paired_decision_delta),
        "lfd_safe_timeout_count": sum(row["termination_reason"] == "decision_limit_safe_abort" for row in lfd),
        "maximum_axial_force_n": result["summary"]["maximum_axial_force_n"],
        "maximum_lateral_force_n": result["summary"]["maximum_lateral_force_n"],
        "unsafe_event_count": result["summary"]["unsafe_event_count"],
        "fault_safe_handling_count": result["summary"]["fault_safe_handling_count"],
    }
    accepted = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_30_4_sealed_evaluation_v1", "date": "2026-08-22",
        "status": "accepted" if accepted else "rejected", "accepted": accepted,
        "check_count": len(checks), "passed_check_count": sum(row["passed"] for row in checks),
        "sealed_condition_execution_opened_once": True,
        "sealed_expert_label_npz_opened": False, "metrics": metrics, "checks": checks,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_4_SEALED_EVALUATION: {'PASS' if accepted else 'FAIL'} ({payload['passed_check_count']}/{payload['check_count']} checks, LfD={lfd_success}/40, unsafe={metrics['unsafe_event_count']})")
    if not accepted:
        for row in checks:
            if not row["passed"]: print(f"  FAIL: {row['name']} detail={row['detail']}")
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
