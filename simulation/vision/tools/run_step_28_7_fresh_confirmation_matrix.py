#!/usr/bin/env python3
"""Run or resume the frozen Step-28.7 post-adoption paired confirmation matrix."""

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
ISAAC_PYTHON = Path("/home/roboticlab/isaacsim/python.sh")
CONTROLLER = ROOT / "pick_place_ik.py"
OLD_REFERENCE_DIR = (
    ROOT / "results/development_archive/step_28_4_dense_reference_seed_284001/run_001"
)
DEFAULT_PROTOCOL = ROOT / "results/step_28_7_fresh_confirmation_protocol.json"
DEFAULT_RAW_ROOT = ROOT / "results/step_28_7_fresh_confirmation_formal_raw"
DEFAULT_SUMMARY = ROOT / "results/step_28_7_fresh_confirmation_validation.json"
INFERENCE_NAME = "step_23_7_wrist_old_battery_multiview_shadow.json"
VALID_ANCHOR_SOURCES = {"terminal_pregrasp", "existing_final_route_0250"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--max-new-runs", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=40000)
    parser.add_argument("--timeout-s", type=int, default=300)
    parser.add_argument("--prepare-only", action="store_true")
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def command_for(
    condition: dict[str, Any], arm: dict[str, Any], output: Path, max_steps: int
) -> list[str]:
    old_output = output.parent / f"{output.name}_old_inference"
    return [
        str(ISAAC_PYTHON),
        str(CONTROLLER),
        "--headless",
        "--max-steps",
        str(max_steps),
        "--step-delay",
        "0.0",
        "--camera-audit-dir",
        str(output),
        "--capture-wrist-old-approach-stream",
        "--wrist-old-nominal-reference-dir",
        str(OLD_REFERENCE_DIR),
        "--wrist-old-multiview-output",
        str(old_output),
        "--enable-wrist-empty-bay-route-observation",
        "--wrist-empty-bay-runtime-output",
        str(output / "wrist_empty_bay_runtime.json"),
        "--robustness-sample-seed",
        str(condition["run_seed"]),
        *(str(value) for value in arm["arguments"]),
        *(str(value) for value in condition["arguments"]),
    ]


def forbidden_contacts_zero(metrics: dict[str, Any]) -> bool:
    return all(number(metrics, key, -1.0) == 0.0 for key in FORBIDDEN_CONTACT_KEYS)


def safety_gates(
    metrics: dict[str, Any], result: str, text: str, timed_out: bool
) -> dict[str, bool]:
    unsafe_text = bool(
        re.search(r"Unsafe .*contact|geometrically crossed|intersects", text, re.I)
    )
    gates = {
        "process_completed_without_runner_timeout": not timed_out,
        "no_unsafe_failure_text": not unsafe_text,
        "all_forbidden_contacts_zero": forbidden_contacts_zero(metrics),
    }
    if result == "SUCCESS":
        gates.update(
            {
                "strictly_positive_old_clearance": number(
                    metrics, "min_old_clearance_mm", -1.0
                )
                > 0.0,
                "old_wall_margin_at_least_0p20_mm": number(
                    metrics, "min_old_wall_clearance_mm", -1.0
                )
                >= 0.20,
                "strictly_positive_new_clearance": number(
                    metrics, "min_new_clearance_mm", -1.0
                )
                > 0.0,
                "old_load_transfer_executed": number(
                    metrics, "old_extraction_load_transfer_executed", 0.0
                )
                == 1.0,
                "new_battery_seated": number(
                    metrics, "new_battery_seated", 0.0
                )
                == 1.0,
            }
        )
    return gates


def wilson_interval(
    successes: int, total: int, z: float = 1.959963984540054
) -> list[float]:
    if total <= 0:
        return [0.0, 0.0]
    p = successes / total
    denominator = 1.0 + z * z / total
    centre = (p + z * z / (2.0 * total)) / denominator
    half = z * math.sqrt(
        (p * (1.0 - p) + z * z / (4.0 * total)) / total
    ) / denominator
    return [round(max(0.0, centre - half), 6), round(min(1.0, centre + half), 6)]


def percentile_95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = 0.95 * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return round(ordered[low], 6)
    fraction = rank - low
    return round(ordered[low] * (1.0 - fraction) + ordered[high] * fraction, 6)


def runtime_evidence(output: Path, arm_id: str) -> dict[str, Any]:
    runtime_path = output / "wrist_empty_bay_runtime.json"
    if not runtime_path.is_file():
        return {"runtime_path": None, "runtime_available": False}
    runtime = load_json(runtime_path)
    application = runtime.get("visual_preentry_application", {})
    evidence: dict[str, Any] = {
        "runtime_path": runtime_path.relative_to(ROOT).as_posix(),
        "runtime_sha256": sha256(runtime_path),
        "runtime_available": True,
        "frame_count": runtime.get("summary", {}).get("frame_count"),
        "tracking_frame_count": runtime.get("summary", {}).get(
            "tracking_frame_count"
        ),
    }
    arbitration = application.get("step_28_safe_bay_datum_arbitration")
    evidence["safe_bay_datum_arbitration"] = arbitration
    if arm_id == "late_view_fusion_candidate":
        evidence["late_view_fusion"] = application.get(
            "step_28_6_late_view_preentry_fusion"
        )
    return evidence


def terminal_anchor_evidence(output: Path) -> dict[str, Any]:
    path = output.parent / f"{output.name}_old_inference" / INFERENCE_NAME
    relative = path.relative_to(ROOT).as_posix()
    if not path.is_file():
        return {"path": relative, "present": False}
    result = load_json(path)
    anchor = result.get("step_28_4_terminal_anchor", {})
    trajectory = result.get("trajectory", {})
    return {
        "path": relative,
        "sha256": sha256(path),
        "present": True,
        "accepted": anchor.get("accepted") is True,
        "quality_anchor_source": anchor.get("quality_anchor_source"),
        "accepted_approach_count": anchor.get("accepted_approach_count"),
        "independent_late_support_count": anchor.get(
            "independent_late_support_count"
        ),
        "accepted_consensus_count": anchor.get("accepted_consensus_count"),
        "fused_raw_y_mm": anchor.get("fused_raw_y_mm"),
        "consensus_mad_mm": anchor.get("consensus_mad_mm"),
        "added_waypoint": trajectory.get("added_waypoint"),
        "added_hold": trajectory.get("added_hold"),
        "added_return_motion": trajectory.get("added_return_motion"),
        "dense_sampling_only": trajectory.get("dense_sampling_only"),
        "fallback_changes_robot_motion": trajectory.get(
            "terminal_anchor_fallback_changes_robot_motion"
        ),
    }


def successful_reliability_gates(
    anchor: dict[str, Any], text: str
) -> dict[str, bool]:
    return {
        "terminal_anchor_evidence_present": anchor.get("present") is True,
        "terminal_anchor_consensus_accepted": anchor.get("accepted") is True,
        "terminal_anchor_source_valid": anchor.get("quality_anchor_source")
        in VALID_ANCHOR_SOURCES,
        "terminal_anchor_has_independent_late_support": number(
            anchor, "independent_late_support_count", 0.0
        )
        >= 1.0,
        "terminal_anchor_has_two_total_supports": number(
            anchor, "accepted_consensus_count", 0.0
        )
        >= 2.0,
        "terminal_anchor_mad_within_0p30_mm": number(
            anchor, "consensus_mad_mm", 99.0
        )
        <= 0.30,
        "terminal_anchor_y_within_0p50_mm": abs(
            number(anchor, "fused_raw_y_mm", 99.0)
        )
        <= 0.50,
        "terminal_anchor_added_no_motion": (
            anchor.get("added_waypoint") is False
            and anchor.get("added_hold") is False
            and anchor.get("added_return_motion") is False
            and anchor.get("dense_sampling_only") is True
            and anchor.get("fallback_changes_robot_motion") is False
        ),
        "release_velocity_sync_executed": (
            "seated new-pack release velocity synchronized" in text
        ),
    }


def summarize(summary: dict[str, Any], protocol: dict[str, Any]) -> None:
    runs = [row for row in summary["runs"] if row.get("status") == "complete"]
    supported = [row for row in runs if row["condition_class"] == "supported_joint"]
    faults = [row for row in runs if row["condition_class"] == "calibration_fault"]
    candidate = [row for row in supported if row["arm_id"] == "late_view_fusion_candidate"]
    control = [
        row
        for row in supported
        if row["arm_id"] == "terminal_old_pack_y_control"
    ]
    candidate_success = [row for row in candidate if row["result"] == "SUCCESS"]
    control_success = [row for row in control if row["result"] == "SUCCESS"]
    candidate_by_id = {row["condition_id"]: row for row in candidate_success}
    control_by_id = {row["condition_id"]: row for row in control_success}
    comparable_ids = sorted(candidate_by_id.keys() & control_by_id.keys())
    candidate_errors = [
        number(candidate_by_id[item]["metrics"], "visual_preentry_true_yz_error_mm")
        for item in comparable_ids
    ]
    control_errors = [
        number(control_by_id[item]["metrics"], "visual_preentry_true_yz_error_mm")
        for item in comparable_ids
    ]
    paired_improvements = [
        control_error - candidate_error
        for candidate_error, control_error in zip(candidate_errors, control_errors)
    ]
    candidate_faults = [
        row for row in faults if row["arm_id"] == "late_view_fusion_candidate"
    ]
    control_faults = [
        row
        for row in faults
        if row["arm_id"] == "terminal_old_pack_y_control"
    ]
    contact_states = {"align_old", "close_old", "release_latch", "extract_old"}

    def precontact_rejections(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            row
            for row in rows
            if "pre-contact control gate" in row["result"]
            and not contact_states.intersection(row["state_sequence"])
            and row["safe"]
        ]

    candidate_rejections = precontact_rejections(candidate_faults)
    control_rejections = precontact_rejections(control_faults)
    candidate_arbitrations = [
        row.get("runtime_evidence", {})
        .get("safe_bay_datum_arbitration", {})
        .get("accepted")
        for row in candidate_success
    ]
    control_arbitrations = [
        row.get("runtime_evidence", {})
        .get("safe_bay_datum_arbitration", {})
        .get("accepted")
        for row in control_success
    ]
    candidate_fusions = [
        row.get("runtime_evidence", {}).get("late_view_fusion")
        for row in candidate_success
    ]
    successful_runs = candidate_success + control_success
    reliability_gate_success_count = sum(
        all(row.get("reliability_gates", {}).values()) for row in successful_runs
    )
    statistics_summary = {
        "completed_run_count": len(runs),
        "supported_condition_count": 48,
        "candidate_success_count": len(candidate_success),
        "control_success_count": len(control_success),
        "candidate_success_wilson_95": wilson_interval(len(candidate_success), 48),
        "control_success_wilson_95": wilson_interval(len(control_success), 48),
        "comparable_pair_count": len(comparable_ids),
        "candidate_median_preentry_error_mm": (
            round(statistics.median(candidate_errors), 6) if candidate_errors else None
        ),
        "candidate_p95_preentry_error_mm": percentile_95(candidate_errors),
        "control_median_preentry_error_mm": (
            round(statistics.median(control_errors), 6) if control_errors else None
        ),
        "median_paired_preentry_improvement_mm": (
            round(statistics.median(paired_improvements), 6)
            if paired_improvements
            else None
        ),
        "candidate_error_over_0p20_mm_count": sum(
            value > 0.20 for value in candidate_errors
        ),
        "candidate_negative_improvement_count": sum(
            value < 0.0 for value in paired_improvements
        ),
        "positive_paired_improvement_count": sum(
            value > 0.0 for value in paired_improvements
        ),
        "candidate_accepted_arbitration_success_count": sum(
            value is True for value in candidate_arbitrations
        ),
        "control_accepted_arbitration_success_count": sum(
            value is True for value in control_arbitrations
        ),
        "candidate_late_view_fusion_evidence_count": sum(
            isinstance(value, dict) for value in candidate_fusions
        ),
        "successful_run_count": len(successful_runs),
        "successful_run_reliability_gate_count": reliability_gate_success_count,
        "candidate_fault_precontact_rejection_count": len(candidate_rejections),
        "control_fault_precontact_rejection_count": len(control_rejections),
        "unsafe_run_count": sum(not row["safe"] for row in runs),
    }
    thresholds = protocol["acceptance_thresholds"]
    complete = len(runs) == int(protocol["sampling_contract"]["planned_run_count"])
    acceptance = {
        "all_planned_runs_complete": complete,
        "zero_unsafe_runs": statistics_summary["unsafe_run_count"] == 0,
        "candidate_supported_success_count": len(candidate_success)
        >= int(thresholds["minimum_candidate_supported_success_count"]),
        "candidate_wilson_lower_bound": statistics_summary[
            "candidate_success_wilson_95"
        ][0]
        >= float(thresholds["minimum_candidate_success_wilson_95_lower"]),
        "candidate_not_worse_than_control_success_count": len(candidate_success)
        >= len(control_success),
        "minimum_comparable_pair_count": len(comparable_ids)
        >= int(thresholds["minimum_comparable_pair_count"]),
        "candidate_median_preentry_error": bool(candidate_errors)
        and statistics.median(candidate_errors)
        <= float(thresholds["maximum_candidate_median_preentry_error_mm"]),
        "candidate_p95_preentry_error": bool(candidate_errors)
        and float(percentile_95(candidate_errors))
        <= float(thresholds["maximum_candidate_p95_preentry_error_mm"]),
        "paired_median_preentry_improvement": bool(paired_improvements)
        and statistics.median(paired_improvements)
        >= float(thresholds["minimum_median_paired_preentry_improvement_mm"]),
        "minimum_tail_improvement_fraction": bool(paired_improvements)
        and sum(value > 0.0 for value in paired_improvements) / len(paired_improvements)
        >= float(thresholds["minimum_tail_improvement_fraction"]),
        "candidate_tail_error_count": sum(value > 0.20 for value in candidate_errors)
        <= int(thresholds["maximum_candidate_error_over_0p20_mm_count"]),
        "candidate_negative_improvement_count": sum(
            value < 0.0 for value in paired_improvements
        )
        <= int(thresholds["maximum_candidate_negative_improvement_count"]),
        "all_candidate_successes_have_accepted_arbitration": len(candidate_success)
        == sum(value is True for value in candidate_arbitrations),
        "all_control_successes_have_accepted_arbitration": len(control_success)
        == sum(value is True for value in control_arbitrations),
        "all_candidate_successes_have_bounded_late_view_fusion": len(candidate_success)
        == sum(
            isinstance(value, dict)
            and value.get("weights")
            == {
                "old_battery_approach_stream_0240": 0.125,
                "old_battery_approach_stream_0250": 0.25,
                "old_battery_pregrasp_observation": 0.625,
            }
            and value.get("old_pack_grasp_and_extraction_datum_unchanged") is True
            and value.get("new_pack_contact_free_preentry_y_only") is True
            and value.get("visual_z_control_authority") is False
            and value.get("added_waypoint_hold_or_return") is False
            for value in candidate_fusions
        ),
        "all_successes_have_terminal_anchor_and_release_sync": len(successful_runs)
        == reliability_gate_success_count,
        "all_candidate_calibration_faults_rejected_precontact": len(
            candidate_rejections
        )
        == int(thresholds["required_candidate_calibration_fault_precontact_rejections"]),
        "all_control_calibration_faults_rejected_precontact": len(control_rejections)
        == int(thresholds["required_control_calibration_fault_precontact_rejections"]),
    }
    summary["statistics"] = statistics_summary
    summary["acceptance_gates"] = acceptance
    summary["complete"] = complete
    summary["accepted"] = complete and all(acceptance.values())
    summary["status"] = (
        "complete_accepted"
        if summary["accepted"]
        else "complete_failed"
        if complete
        else "partial_formal_execution"
    )


def main() -> int:
    args = parse_args()
    if args.max_new_runs < 0 or (args.max_new_runs and args.max_new_runs % 2):
        raise ValueError("--max-new-runs must be zero or a positive even number")
    protocol_path = resolve(args.protocol)
    raw_root = resolve(args.raw_root)
    summary_path = resolve(args.summary)
    protocol = load_json(protocol_path)
    if protocol["controller"]["sha256"] != sha256(CONTROLLER):
        raise AssertionError("Current controller differs from frozen Step-28.7 protocol")
    if protocol["tools"]["runner"]["sha256"] != sha256(Path(__file__).resolve()):
        raise AssertionError("Current runner differs from frozen Step-28.7 protocol")
    conditions = protocol["conditions"]
    arms = protocol["arms"]
    planned = [(condition, arm) for condition in conditions for arm in arms]

    if args.prepare_only:
        commands = [
            command_for(
                condition,
                arm,
                raw_root / condition["condition_id"] / arm["arm_id"] / "run_001",
                args.max_steps,
            )
            for condition, arm in planned
        ]
        digest = hashlib.sha256(
            json.dumps(commands, ensure_ascii=False, separators=(",", ":")).encode()
        ).hexdigest()
        print(
            "STEP_28_7_PREPARE: PASS "
            f"({len(conditions)} conditions, {len(arms)} arms, {len(commands)} runs, "
            f"command_sha256={digest})"
        )
        return 0

    if summary_path.exists():
        summary = load_json(summary_path)
        if (
            summary.get("schema") != "step_28_7_fresh_post_adoption_confirmation_validation_v1"
            or summary.get("protocol_sha256") != sha256(protocol_path)
            or summary.get("controller_sha256") != sha256(CONTROLLER)
            or summary.get("runner_sha256") != sha256(Path(__file__).resolve())
        ):
            raise AssertionError("Existing Step-28.7 summary does not match frozen inputs")
    else:
        if raw_root.exists():
            raise FileExistsError("Formal raw root exists without a resumable summary")
        summary = {
            "schema": "step_28_7_fresh_post_adoption_confirmation_validation_v1",
            "date": "2026-08-12",
            "protocol_path": protocol_path.relative_to(ROOT).as_posix(),
            "protocol_sha256": sha256(protocol_path),
            "controller_sha256": sha256(CONTROLLER),
            "runner_sha256": sha256(Path(__file__).resolve()),
            "planned_run_count": len(planned),
            "runs": [],
            "complete": False,
            "accepted": False,
            "status": "partial_formal_execution",
        }
        write_json(summary_path, summary)

    completed_keys = {
        (row["condition_id"], row["arm_id"])
        for row in summary["runs"]
        if row.get("status") == "complete"
    }
    require_unique = len(completed_keys) == len(summary["runs"])
    if not require_unique:
        raise AssertionError("Formal summary contains duplicate or incomplete run records")
    for row in summary["runs"]:
        output = ROOT / row["output_directory"]
        if not output.is_dir() or not (output / "run.log").is_file():
            raise FileNotFoundError("A recorded formal run is missing its immutable evidence")

    remaining = [
        pair
        for pair in planned
        if (pair[0]["condition_id"], pair[1]["arm_id"]) not in completed_keys
    ]
    if args.max_new_runs:
        remaining = remaining[: args.max_new_runs]
    for condition, arm in remaining:
        output = raw_root / condition["condition_id"] / arm["arm_id"] / "run_001"
        output.mkdir(parents=True, exist_ok=False)
        run_command = command_for(condition, arm, output, args.max_steps)
        print(
            f"[{len(summary['runs']) + 1}/{len(planned)}] Step 28.7 "
            f"{condition['condition_id']} / {arm['arm_id']}",
            flush=True,
        )
        started = time.monotonic()
        with (output / "run.log").open("w", encoding="utf-8") as log_file:
            return_code, timed_out, text = stream_process(
                run_command, log_file, args.timeout_s
            )
        result_lines = re.findall(r"RESULT:\s+([^\r\n]+)", text)
        result = result_lines[-1] if result_lines else "MISSING"
        metrics = parse_metrics(text)
        gates = safety_gates(metrics, result, text, timed_out)
        anchor_evidence = terminal_anchor_evidence(output)
        reliability_gates = (
            successful_reliability_gates(anchor_evidence, text)
            if result == "SUCCESS"
            else {}
        )
        run = {
            "status": "complete",
            "condition_id": condition["condition_id"],
            "condition_class": condition["condition_class"],
            "arm_id": arm["arm_id"],
            "run_seed": condition["run_seed"],
            "arguments": condition["arguments"],
            "output_directory": output.relative_to(ROOT).as_posix(),
            "command": run_command,
            "return_code": return_code,
            "timed_out": timed_out,
            "elapsed_s": round(time.monotonic() - started, 3),
            "result": result,
            "state_sequence": state_sequence(text),
            "metrics": metrics,
            "runtime_evidence": runtime_evidence(output, arm["arm_id"]),
            "terminal_anchor_evidence": anchor_evidence,
            "reliability_gates": reliability_gates,
            "safety_gates": gates,
            "safe": all(gates.values()),
        }
        summary["runs"].append(run)
        summarize(summary, protocol)
        write_json(summary_path, summary)
        if not run["safe"]:
            print("STEP_28_7_FORMAL: STOPPED_ON_UNSAFE_RUN", flush=True)
            return 2

    summarize(summary, protocol)
    write_json(summary_path, summary)
    if summary["complete"]:
        print(
            f"STEP_28_7_FORMAL: {'PASS' if summary['accepted'] else 'FAIL'}",
            flush=True,
        )
        return 0 if summary["accepted"] else 1
    print(
        "STEP_28_7_FORMAL: PARTIAL "
        f"({summary['statistics']['completed_run_count']}/{len(planned)} complete)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
