#!/usr/bin/env python3
"""Run or resume the frozen 128-run Step-28.9 formal confirmation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import time

import run_step_28_8_quality_residual_development as base


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_28_9_fresh_confirmation_protocol.json"
AUDIT = ROOT / "results/step_28_9_fresh_confirmation_protocol_audit.json"
RAW = ROOT / "results/step_28_9_fresh_confirmation_formal_raw"
SUMMARY = ROOT / "results/step_28_9_fresh_confirmation_validation.json"
CANDIDATE = ROOT / "steps/experiments/step_28_8_quality_residual_preentry_adopted.py"
CONTROL = ROOT / "steps/experiments/step_28_6_late_view_preentry_fusion_adopted.py"
base.CANDIDATE = CANDIDATE
base.CONTROL = CONTROL


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def wilson(successes: int, total: int) -> list[float]:
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denominator
    return [round(centre - half, 6), round(centre + half, 6)]


def summarize(summary: dict, protocol: dict) -> None:
    runs = summary["runs"]
    supported = [row for row in runs if row["condition_class"] == "supported_joint"]
    faults = [row for row in runs if row["condition_class"] == "calibration_fault"]
    candidate = [row for row in supported if row["arm_id"] == "quality_residual_candidate"]
    control = [row for row in supported if row["arm_id"] == "step_28_6_fixed_fusion_control"]
    candidate_success = [row for row in candidate if row["result"] == "SUCCESS"]
    control_success = [row for row in control if row["result"] == "SUCCESS"]
    candidate_by_id = {row["condition_id"]: row for row in candidate_success}
    control_by_id = {row["condition_id"]: row for row in control_success}
    paired_ids = sorted(candidate_by_id.keys() & control_by_id.keys())
    candidate_errors = [base.number(candidate_by_id[key]["metrics"], "visual_preentry_true_yz_error_mm") for key in paired_ids]
    control_errors = [base.number(control_by_id[key]["metrics"], "visual_preentry_true_yz_error_mm") for key in paired_ids]
    improvements = [control_error - candidate_error for candidate_error, control_error in zip(candidate_errors, control_errors)]
    candidate_faults = [row for row in faults if row["arm_id"] == "quality_residual_candidate"]
    control_faults = [row for row in faults if row["arm_id"] == "step_28_6_fixed_fusion_control"]
    candidate_rejections = [row for row in candidate_faults if row["expected_contract"] and row["safe"]]
    control_rejections = [row for row in control_faults if row["expected_contract"] and row["safe"]]
    all_success = candidate_success + control_success
    minimum = lambda key: min((base.number(row["metrics"], key) for row in all_success), default=None)
    stats = {
        "completed_run_count": len(runs),
        "candidate_success_count": len(candidate_success),
        "control_success_count": len(control_success),
        "candidate_success_wilson_95": wilson(len(candidate_success), 48),
        "control_success_wilson_95": wilson(len(control_success), 48),
        "comparable_pair_count": len(paired_ids),
        "candidate_median_preentry_error_mm": round(statistics.median(candidate_errors), 6) if candidate_errors else None,
        "candidate_p95_preentry_error_mm": round(base.percentile95(candidate_errors), 6) if candidate_errors else None,
        "candidate_maximum_preentry_error_mm": round(max(candidate_errors), 6) if candidate_errors else None,
        "control_median_preentry_error_mm": round(statistics.median(control_errors), 6) if control_errors else None,
        "control_p95_preentry_error_mm": round(base.percentile95(control_errors), 6) if control_errors else None,
        "median_paired_preentry_improvement_mm": round(statistics.median(improvements), 6) if improvements else None,
        "positive_paired_improvement_count": sum(value > 0 for value in improvements),
        "negative_paired_improvement_count": sum(value < 0 for value in improvements),
        "candidate_error_over_0p20_mm_count": sum(value > 0.20 for value in candidate_errors),
        "candidate_fault_precontact_rejection_count": len(candidate_rejections),
        "control_fault_precontact_rejection_count": len(control_rejections),
        "unsafe_run_count": sum(not row["safe"] for row in runs),
        "minimum_old_clearance_mm": minimum("min_old_clearance_mm"),
        "minimum_old_wall_clearance_mm": minimum("min_old_wall_clearance_mm"),
        "minimum_new_clearance_mm": minimum("min_new_clearance_mm"),
    }
    thresholds = protocol["acceptance_thresholds"]
    complete = len(runs) == 128
    gates = {
        "all_planned_runs_complete": complete,
        "all_expected_contracts": complete and all(row["expected_contract"] for row in runs),
        "zero_unsafe_runs": stats["unsafe_run_count"] == 0,
        "candidate_supported_success_count": len(candidate_success) >= thresholds["minimum_candidate_supported_success_count"],
        "candidate_wilson_lower_bound": stats["candidate_success_wilson_95"][0] >= thresholds["minimum_candidate_success_wilson_95_lower"],
        "candidate_not_worse_than_control_success_count": len(candidate_success) >= len(control_success),
        "minimum_comparable_pair_count": len(paired_ids) >= thresholds["minimum_comparable_pair_count"],
        "candidate_median_preentry_error": bool(candidate_errors) and statistics.median(candidate_errors) <= thresholds["maximum_candidate_median_preentry_error_mm"],
        "candidate_p95_preentry_error": bool(candidate_errors) and base.percentile95(candidate_errors) <= thresholds["maximum_candidate_p95_preentry_error_mm"],
        "candidate_maximum_preentry_error": bool(candidate_errors) and max(candidate_errors) <= thresholds["maximum_candidate_preentry_error_mm"],
        "candidate_p95_strictly_better_than_control": bool(candidate_errors) and base.percentile95(candidate_errors) < base.percentile95(control_errors),
        "paired_median_preentry_improvement": bool(improvements) and statistics.median(improvements) >= thresholds["minimum_median_paired_preentry_improvement_mm"],
        "positive_paired_improvement_count": sum(value > 0 for value in improvements) >= thresholds["minimum_positive_paired_improvement_count"],
        "negative_paired_improvement_count": sum(value < 0 for value in improvements) <= thresholds["maximum_negative_paired_improvement_count"],
        "candidate_tail_error_count": sum(value > 0.20 for value in candidate_errors) <= thresholds["maximum_candidate_error_over_0p20_mm_count"],
        "all_candidate_faults_rejected_precontact": len(candidate_rejections) == thresholds["required_candidate_calibration_fault_precontact_rejections"],
        "all_control_faults_rejected_precontact": len(control_rejections) == thresholds["required_control_calibration_fault_precontact_rejections"],
    }
    summary["statistics"] = stats
    summary["acceptance_gates"] = gates
    summary["complete"] = complete
    summary["accepted"] = complete and all(gates.values())
    summary["status"] = "complete_accepted" if summary["accepted"] else "complete_failed" if complete else "partial_formal_execution"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-new-runs", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=40000)
    parser.add_argument("--timeout-s", type=int, default=300)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    protocol, audit = load(PROTOCOL), load(AUDIT)
    if audit.get("accepted") is not True or audit.get("protocol_sha256") != sha(PROTOCOL):
        raise AssertionError("Step-28.9 protocol audit missing or differs")
    for name, item in protocol["source_locks"].items():
        if sha(ROOT / item["path"]) != item["sha256"]:
            raise AssertionError(f"Step-28.9 source lock differs: {name}")
    planned = [(condition, arm) for condition in protocol["conditions"] for arm in condition["arms"]]
    if args.prepare_only:
        for condition, arm in planned:
            base.command(condition, arm, RAW / condition["condition_id"] / arm / "run_001", args.max_steps)
        digest = hashlib.sha256(json.dumps([base.command(c, a, RAW / c["condition_id"] / a / "run_001", args.max_steps) for c, a in planned], separators=(",", ":")).encode()).hexdigest()
        print(f"STEP_28_9_PREPARE: PASS (128 commands, command_sha256={digest})")
        return 0
    if SUMMARY.exists():
        summary = load(SUMMARY)
        if summary.get("protocol_sha256") != sha(PROTOCOL) or summary.get("runner_sha256") != sha(Path(__file__).resolve()):
            raise AssertionError("Existing Step-28.9 summary differs from frozen inputs")
    else:
        if RAW.exists():
            raise FileExistsError("Formal raw root exists without resumable validation")
        summary = {
            "schema": "step_28_9_fresh_post_adoption_confirmation_validation_v1",
            "date": "2026-08-13",
            "protocol_sha256": sha(PROTOCOL),
            "candidate_sha256": sha(CANDIDATE),
            "control_sha256": sha(CONTROL),
            "model_sha256": sha(base.MODEL),
            "runner_sha256": sha(Path(__file__).resolve()),
            "planned_run_count": 128,
            "runs": [],
            "complete": False,
            "accepted": False,
            "status": "partial_formal_execution",
        }
        SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    completed = {(row["condition_id"], row["arm_id"]) for row in summary["runs"]}
    remaining = [(condition, arm) for condition, arm in planned if (condition["condition_id"], arm) not in completed]
    if args.max_new_runs:
        remaining = remaining[: args.max_new_runs]
    for condition, arm in remaining:
        output = RAW / condition["condition_id"] / arm / "run_001"
        output.mkdir(parents=True, exist_ok=False)
        command = base.command(condition, arm, output, args.max_steps)
        print(f"[{len(summary['runs']) + 1}/128] Step 28.9 {condition['condition_id']} / {arm}", flush=True)
        started = time.monotonic()
        with (output / "run.log").open("w", encoding="utf-8") as log:
            return_code, timed_out, text = base.stream_process(command, log, args.timeout_s)
        lines = re.findall(r"RESULT:\s+([^\r\n]+)", text)
        result = lines[-1] if lines else "MISSING"
        evaluation, per_run_contract = base.evaluate(condition, arm, result, text, timed_out, output)
        metrics, gates = evaluation["metrics"], evaluation["gates"]
        safety_keys = ["runner_not_timed_out", "no_unsafe_text", "six_forbidden_contacts_zero"]
        if result == "SUCCESS":
            safety_keys += ["positive_old_clearance", "old_wall_clearance_at_least_0p20_mm", "positive_new_clearance"]
        safe = all(gates.get(key, False) for key in safety_keys)
        expected_contract = result == "SUCCESS" if condition["condition_class"] == "supported_joint" else gates.get("expected_precontact_rejection", False)
        summary["runs"].append({
            "status": "complete", "condition_id": condition["condition_id"], "condition_class": condition["condition_class"],
            "arm_id": arm, "run_seed": condition["run_seed"], "arguments": condition["arguments"],
            "output_directory": output.relative_to(ROOT).as_posix(), "command": command,
            "return_code": return_code, "timed_out": timed_out, "elapsed_s": round(time.monotonic() - started, 3),
            "result": result, "state_sequence": base.state_sequence(text), "metrics": metrics,
            "evidence": evaluation["evidence"], "gates": gates, "per_run_contract": per_run_contract,
            "expected_contract": expected_contract, "safe": safe,
        })
        summarize(summary, protocol)
        write(SUMMARY, summary)
        if not safe:
            print("STEP_28_9_FORMAL: STOPPED_ON_UNSAFE_RUN", flush=True)
            return 2
    summarize(summary, protocol)
    write(SUMMARY, summary)
    if summary["complete"]:
        print(f"STEP_28_9_FORMAL: {'PASS' if summary['accepted'] else 'FAIL'}", flush=True)
        return 0 if summary["accepted"] else 1
    print(f"STEP_28_9_FORMAL: PARTIAL ({len(summary['runs'])}/128 complete)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
