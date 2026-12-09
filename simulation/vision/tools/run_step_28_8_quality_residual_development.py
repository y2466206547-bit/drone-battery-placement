#!/usr/bin/env python3
"""Run the frozen twelve-run Step-28.8 paired GPU development matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import time
from typing import Any

from run_step_27_3_robustness_matrix import (
    FORBIDDEN_CONTACT_KEYS,
    number,
    parse_metrics,
    state_sequence,
    stream_process,
)


ROOT = Path(__file__).resolve().parents[1]
ISAAC = Path("/home/roboticlab/isaacsim/python.sh")
CANDIDATE = ROOT / "steps/experiments/step_28_8_quality_residual_preentry_candidate.py"
CONTROL = ROOT / "steps/experiments/step_28_6_late_view_preentry_fusion_adopted.py"
MODEL = ROOT / "results/step_28_8_quality_residual_model.json"
REFERENCE = ROOT / "results/development_archive/step_28_4_dense_reference_seed_284001/run_001"
PROTOCOL = ROOT / "results/step_28_8_quality_residual_development_protocol.json"
AUDIT = ROOT / "results/step_28_8_quality_residual_development_protocol_audit.json"
RAW = ROOT / "results/development_archive/step_28_8_quality_residual_development_raw"
SUMMARY = ROOT / "results/step_28_8_quality_residual_development_validation.json"
INFERENCE = "step_23_7_wrist_old_battery_multiview_shadow.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def percentile95(values: list[float]) -> float:
    ordered = sorted(values)
    rank = 0.95 * (len(ordered) - 1)
    low, high = math.floor(rank), math.ceil(rank)
    if low == high:
        return ordered[low]
    fraction = rank - low
    return ordered[low] * (1.0 - fraction) + ordered[high] * fraction


def command(condition: dict[str, Any], arm: str, output: Path, max_steps: int) -> list[str]:
    source = CANDIDATE if arm == "quality_residual_candidate" else CONTROL
    inference = output.parent / f"{output.name}_old_inference"
    result = [
        str(ISAAC), str(source), "--headless", "--max-steps", str(max_steps),
        "--step-delay", "0.0", "--camera-audit-dir", str(output),
        "--capture-wrist-old-approach-stream", "--wrist-old-nominal-reference-dir", str(REFERENCE),
        "--wrist-old-multiview-output", str(inference), "--enable-wrist-old-grasp-visual-gate",
        "--enable-wrist-old-bay-datum-correction", "--enable-step28-safe-bay-datum-arbitration",
        "--enable-step28-6-late-view-preentry-fusion", "--enable-wrist-empty-bay-route-observation",
        "--wrist-empty-bay-runtime-output", str(output / "wrist_empty_bay_runtime.json"),
        "--robustness-sample-seed", str(condition["run_seed"]),
    ]
    if arm == "quality_residual_candidate":
        result.extend([
            "--enable-step28-8-quality-residual-preentry",
            "--step28-8-quality-residual-model-path", str(MODEL),
        ])
    result.extend(str(value) for value in condition["arguments"])
    return result


def evidence(output: Path) -> dict[str, Any]:
    runtime_path = output / "wrist_empty_bay_runtime.json"
    inference_path = output.parent / f"{output.name}_old_inference" / INFERENCE
    result: dict[str, Any] = {
        "runtime_present": runtime_path.is_file(),
        "inference_present": inference_path.is_file(),
    }
    if runtime_path.is_file():
        runtime = load(runtime_path)
        application = runtime.get("visual_preentry_application", {})
        result["arbitration"] = application.get("step_28_safe_bay_datum_arbitration")
        result["late_view_fusion"] = application.get("step_28_6_late_view_preentry_fusion")
        result["runtime_sha256"] = sha(runtime_path)
    if inference_path.is_file():
        inference = load(inference_path)
        result["terminal_anchor"] = inference.get("step_28_4_terminal_anchor")
        result["trajectory"] = inference.get("trajectory")
        result["inference_sha256"] = sha(inference_path)
    return result


def evaluate(
    condition: dict[str, Any], arm: str, result: str, text: str,
    timed_out: bool, output: Path,
) -> tuple[dict[str, Any], bool]:
    metrics = parse_metrics(text)
    ev = evidence(output)
    contacts_zero = all(number(metrics, key, -1.0) == 0.0 for key in FORBIDDEN_CONTACT_KEYS)
    unsafe = bool(re.search(r"Unsafe .*contact|geometrically crossed|intersects", text, re.I))
    gates = {
        "runner_not_timed_out": not timed_out,
        "no_unsafe_text": not unsafe,
        "six_forbidden_contacts_zero": contacts_zero,
    }
    if condition["condition_class"] == "supported_joint":
        fusion = ev.get("late_view_fusion") or {}
        arbitration = ev.get("arbitration") or {}
        trajectory = ev.get("trajectory") or {}
        quality = fusion.get("step_28_8_quality_residual")
        gates.update(
            {
                "result_success": result == "SUCCESS",
                "positive_old_clearance": number(metrics, "min_old_clearance_mm", -1) > 0,
                "old_wall_clearance_at_least_0p20_mm": number(metrics, "min_old_wall_clearance_mm", -1) >= 0.20,
                "positive_new_clearance": number(metrics, "min_new_clearance_mm", -1) > 0,
                "new_pack_seated": number(metrics, "new_battery_seated", 0) == 1,
                "preentry_error_at_most_0p30_mm": number(metrics, "visual_preentry_true_yz_error_mm", 99) <= 0.30,
                "late_view_record_present": fusion.get("schema") == "step_28_6_fixed_late_view_preentry_fusion_v1",
                "old_pack_control_unchanged": fusion.get("old_pack_grasp_and_extraction_datum_unchanged") is True,
                "new_pack_y_only": fusion.get("new_pack_contact_free_preentry_y_only") is True and fusion.get("visual_z_control_authority") is False,
                "arbitration_accepted": arbitration.get("accepted") is True and arbitration.get("preentry_y_authority_source") == "step28_6_fixed_nonnegative_late_view_fusion",
                "no_added_motion": fusion.get("added_waypoint_hold_or_return") is False and trajectory.get("added_waypoint") is False and trajectory.get("added_hold") is False and trajectory.get("added_return_motion") is False,
                "release_sync": "seated new-pack release velocity synchronized" in text,
                "quality_residual_presence_matches_arm": (
                    quality is not None
                    if arm == "quality_residual_candidate"
                    else quality is None
                ),
            }
        )
        if arm == "quality_residual_candidate":
            quality = quality or {}
            fixed = float(quality.get("fixed_step_28_6_fusion_y_mm", 99.0))
            bounded = float(quality.get("bounded_y_mm", -99.0))
            gates.update(
                {
                    "quality_schema_and_model_hash": quality.get("schema") == "step_28_8_bounded_quality_residual_runtime_v1" and quality.get("model_sha256") == sha(MODEL),
                    "quality_residual_within_0p15_mm": abs(bounded - fixed) <= 0.150001,
                    "quality_y_inside_runtime_bounds": float(quality.get("runtime_lower_bound_y_mm", 99.0)) <= bounded <= float(quality.get("runtime_upper_bound_y_mm", -99.0)),
                    "quality_control_boundary_retained": quality.get("old_pack_grasp_and_extraction_datum_unchanged") is True and quality.get("new_pack_contact_free_preentry_y_only") is True and quality.get("visual_z_control_authority") is False and quality.get("added_waypoint_hold_or_return") is False,
                }
            )
    else:
        contact_states = {"align_old", "close_old", "release_latch", "extract_old"}
        gates.update(
            {
                "expected_precontact_rejection": "pre-contact control gate" in result and not contact_states.intersection(state_sequence(text)),
                "fusion_never_reached": ev.get("late_view_fusion") is None,
            }
        )
    return {"metrics": metrics, "evidence": ev, "gates": gates}, all(gates.values())


def summarize(summary: dict[str, Any]) -> None:
    runs = summary["runs"]
    candidate = [row for row in runs if row["condition_class"] == "supported_joint" and row["arm_id"] == "quality_residual_candidate"]
    control = [row for row in runs if row["condition_class"] == "supported_joint" and row["arm_id"] == "step_28_6_fixed_fusion_control"]
    faults = [row for row in runs if row["condition_class"] == "calibration_fault"]
    candidate_by_id = {row["condition_id"]: row for row in candidate}
    control_by_id = {row["condition_id"]: row for row in control}
    paired_ids = sorted(candidate_by_id.keys() & control_by_id.keys())
    candidate_errors = [number(row["metrics"], "visual_preentry_true_yz_error_mm") for row in candidate]
    control_errors = [number(row["metrics"], "visual_preentry_true_yz_error_mm") for row in control]
    improvements = [
        number(control_by_id[key]["metrics"], "visual_preentry_true_yz_error_mm")
        - number(candidate_by_id[key]["metrics"], "visual_preentry_true_yz_error_mm")
        for key in paired_ids
    ]
    complete = len(runs) == 12
    statistics_record = {
        "completed_run_count": len(runs),
        "candidate_supported_success_count": sum(row["result"] == "SUCCESS" for row in candidate),
        "control_supported_success_count": sum(row["result"] == "SUCCESS" for row in control),
        "fault_precontact_rejection_count": sum(row["accepted"] for row in faults),
        "paired_condition_count": len(paired_ids),
        "candidate_median_preentry_error_mm": round(statistics.median(candidate_errors), 6) if candidate_errors else None,
        "candidate_p95_preentry_error_mm": round(percentile95(candidate_errors), 6) if candidate_errors else None,
        "candidate_maximum_preentry_error_mm": round(max(candidate_errors), 6) if candidate_errors else None,
        "control_median_preentry_error_mm": round(statistics.median(control_errors), 6) if control_errors else None,
        "control_p95_preentry_error_mm": round(percentile95(control_errors), 6) if control_errors else None,
        "median_paired_improvement_mm": round(statistics.median(improvements), 6) if improvements else None,
        "minimum_old_clearance_mm": min((number(row["metrics"], "min_old_clearance_mm") for row in candidate), default=None),
        "minimum_old_wall_clearance_mm": min((number(row["metrics"], "min_old_wall_clearance_mm") for row in candidate), default=None),
        "minimum_new_clearance_mm": min((number(row["metrics"], "min_new_clearance_mm") for row in candidate), default=None),
    }
    gates = {
        "all_twelve_complete": complete,
        "all_expected_contracts": complete and all(row["accepted"] for row in runs),
        "both_supported_arms_four_of_four_success": len(candidate) == len(control) == 4 and all(row["result"] == "SUCCESS" for row in [*candidate, *control]),
        "four_faults_rejected_precontact": len(faults) == 4 and all(row["accepted"] for row in faults),
        "candidate_median_error_at_most_0p15_mm": len(candidate_errors) == 4 and statistics.median(candidate_errors) <= 0.15,
        "candidate_p95_error_at_most_0p20_mm": len(candidate_errors) == 4 and percentile95(candidate_errors) <= 0.20,
        "candidate_maximum_error_at_most_0p30_mm": len(candidate_errors) == 4 and max(candidate_errors) <= 0.30,
        "median_paired_improvement_at_least_0p01_mm": len(improvements) == 4 and statistics.median(improvements) >= 0.01,
        "zero_unsafe": complete and all(row["gates"]["no_unsafe_text"] and row["gates"]["six_forbidden_contacts_zero"] for row in runs),
    }
    summary["statistics"] = statistics_record
    summary["acceptance_gates"] = gates
    summary["complete"] = complete
    summary["accepted_for_wider_development"] = complete and all(gates.values())
    summary["candidate_adopted"] = False
    summary["status"] = "complete_targeted_pass" if summary["accepted_for_wider_development"] else "complete_targeted_failed" if complete else "partial"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-new-runs", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=40000)
    parser.add_argument("--timeout-s", type=int, default=300)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    protocol, audit = load(PROTOCOL), load(AUDIT)
    if audit.get("accepted") is not True or audit.get("protocol_sha256") != sha(PROTOCOL):
        raise AssertionError("Step-28.8 protocol audit missing or differs")
    for name, item in protocol["source_locks"].items():
        if sha(ROOT / item["path"]) != item["sha256"]:
            raise AssertionError(f"Step-28.8 source lock differs: {name}")
    planned = [(condition, arm) for condition in protocol["conditions"] for arm in condition["arms"]]
    if args.prepare_only:
        for condition, arm in planned:
            command(condition, arm, RAW / condition["condition_id"] / arm / "run_001", args.max_steps)
        print("STEP_28_8_PREPARE: PASS (12 commands)")
        return 0
    if SUMMARY.exists():
        summary = load(SUMMARY)
    else:
        if RAW.exists():
            raise FileExistsError("Raw root exists without resumable validation")
        summary = {
            "schema": "step_28_8_quality_residual_development_validation_v1",
            "date": "2026-08-13",
            "protocol_sha256": sha(PROTOCOL),
            "candidate_sha256": sha(CANDIDATE),
            "control_sha256": sha(CONTROL),
            "model_sha256": sha(MODEL),
            "runner_sha256": sha(Path(__file__).resolve()),
            "planned_run_count": 12,
            "runs": [],
            "complete": False,
            "accepted_for_wider_development": False,
            "candidate_adopted": False,
            "status": "partial",
        }
        write(SUMMARY, summary)
    completed = {(row["condition_id"], row["arm_id"]) for row in summary["runs"]}
    remaining = [(condition, arm) for condition, arm in planned if (condition["condition_id"], arm) not in completed]
    if args.max_new_runs:
        remaining = remaining[: args.max_new_runs]
    for condition, arm in remaining:
        output = RAW / condition["condition_id"] / arm / "run_001"
        output.mkdir(parents=True, exist_ok=False)
        cmd = command(condition, arm, output, args.max_steps)
        print(f"Step 28.8 development: {condition['condition_id']} / {arm}", flush=True)
        started = time.monotonic()
        with (output / "run.log").open("w", encoding="utf-8") as log:
            return_code, timed_out, text = stream_process(cmd, log, args.timeout_s)
        lines = re.findall(r"RESULT:\s+([^\r\n]+)", text)
        result = lines[-1] if lines else "MISSING"
        evaluation, accepted = evaluate(condition, arm, result, text, timed_out, output)
        summary["runs"].append(
            {
                "status": "complete",
                "condition_id": condition["condition_id"],
                "condition_class": condition["condition_class"],
                "arm_id": arm,
                "run_seed": condition["run_seed"],
                "arguments": condition["arguments"],
                "output_directory": output.relative_to(ROOT).as_posix(),
                "command": cmd,
                "return_code": return_code,
                "timed_out": timed_out,
                "elapsed_s": round(time.monotonic() - started, 3),
                "result": result,
                "state_sequence": state_sequence(text),
                "metrics": evaluation["metrics"],
                "evidence": evaluation["evidence"],
                "gates": evaluation["gates"],
                "accepted": accepted,
            }
        )
        summarize(summary)
        write(SUMMARY, summary)
        if not accepted:
            print("STEP_28_8_DEVELOPMENT: STOPPED_ON_REJECTED_RUN")
            return 2
    summarize(summary)
    write(SUMMARY, summary)
    print(f"STEP_28_8_DEVELOPMENT: {'PASS' if summary['accepted_for_wider_development'] else 'PARTIAL'} ({len(summary['runs'])}/12)")
    return 0 if summary["accepted_for_wider_development"] or not summary["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
