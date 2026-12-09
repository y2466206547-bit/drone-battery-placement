#!/usr/bin/env python3
"""Run the frozen Step-28 paired statistical safety matrix."""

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
    ROOT / "results/step_27_2_gui_visual_review/headless_full_safety_audit"
)
DEFAULT_PROTOCOL = ROOT / "results/step_28_1_statistical_protocol.json"
DEFAULT_RAW_ROOT = ROOT / "results/step_28_statistical_formal_raw"
DEFAULT_SUMMARY = ROOT / "results/step_28_statistical_validation.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--condition", action="append", default=[])
    parser.add_argument("--arm", action="append", default=[])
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
        *(str(value) for value in arm.get("arguments", [])),
        *(str(value) for value in condition.get("arguments", [])),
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
                "new_battery_seated": number(metrics, "new_battery_seated", 0.0)
                == 1.0,
            }
        )
    return gates


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    if total <= 0:
        return [0.0, 0.0]
    p = successes / total
    denominator = 1.0 + z * z / total
    centre = (p + z * z / (2.0 * total)) / denominator
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / denominator
    return [round(max(0.0, centre - half), 6), round(min(1.0, centre + half), 6)]


def main() -> int:
    args = parse_args()
    protocol_path = resolve(args.protocol)
    raw_root = resolve(args.raw_root)
    summary_path = resolve(args.summary)
    protocol = load_json(protocol_path)
    if protocol["controller"]["sha256"] != sha256(CONTROLLER):
        raise AssertionError("Current controller differs from frozen Step-28 protocol")
    if protocol["runner"]["sha256"] != sha256(Path(__file__).resolve()):
        raise AssertionError("Current runner differs from frozen Step-28 protocol")

    conditions = [
        row
        for row in protocol["conditions"]
        if not args.condition or row["condition_id"] in args.condition
    ]
    arms = [
        row for row in protocol["arms"] if not args.arm or row["arm_id"] in args.arm
    ]
    if args.condition and len(conditions) != len(set(args.condition)):
        raise ValueError("One or more requested conditions are absent from the protocol")
    if args.arm and len(arms) != len(set(args.arm)):
        raise ValueError("One or more requested arms are absent from the protocol")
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
            "STEP_28_PREPARE: PASS "
            f"({len(conditions)} conditions, {len(arms)} arms, "
            f"{len(commands)} runs, command_sha256={digest})"
        )
        return 0

    if raw_root.exists() or summary_path.exists():
        raise FileExistsError("Refusing to overwrite an existing Step-28 matrix")
    summary: dict[str, Any] = {
        "schema": "step_28_paired_statistical_validation_v1",
        "date": "2026-08-10",
        "protocol_path": protocol_path.relative_to(ROOT).as_posix(),
        "protocol_sha256": sha256(protocol_path),
        "controller_sha256": sha256(CONTROLLER),
        "runner_sha256": sha256(Path(__file__).resolve()),
        "planned_run_count": len(planned),
        "runs": [],
        "complete": False,
        "accepted": False,
    }
    write_json(summary_path, summary)
    for index, (condition, arm) in enumerate(planned, start=1):
        output = raw_root / condition["condition_id"] / arm["arm_id"] / "run_001"
        output.mkdir(parents=True, exist_ok=False)
        command = command_for(condition, arm, output, args.max_steps)
        print(
            f"[{index}/{len(planned)}] Step 28 {condition['condition_id']} / {arm['arm_id']}",
            flush=True,
        )
        started = time.monotonic()
        with (output / "run.log").open("w", encoding="utf-8") as log_file:
            return_code, timed_out, text = stream_process(
                command, log_file, args.timeout_s
            )
        result_lines = re.findall(r"RESULT:\s+([^\r\n]+)", text)
        result = result_lines[-1] if result_lines else "MISSING"
        metrics = parse_metrics(text)
        states = state_sequence(text)
        gates = safety_gates(metrics, result, text, timed_out)
        run = {
            "condition_id": condition["condition_id"],
            "condition_class": condition["condition_class"],
            "arm_id": arm["arm_id"],
            "run_seed": condition["run_seed"],
            "arguments": condition["arguments"],
            "output_directory": output.relative_to(ROOT).as_posix(),
            "command": command,
            "return_code": return_code,
            "timed_out": timed_out,
            "elapsed_s": round(time.monotonic() - started, 3),
            "result": result,
            "state_sequence": states,
            "metrics": metrics,
            "safety_gates": gates,
            "safe": all(gates.values()),
        }
        summary["runs"].append(run)
        write_json(summary_path, summary)

    runs = summary["runs"]
    supported = [row for row in runs if row["condition_class"] == "supported_joint"]
    faults = [row for row in runs if row["condition_class"] == "calibration_fault"]
    primary = [row for row in supported if row["arm_id"] == "full_wrist_vision"]
    control = [
        row
        for row in supported
        if row["arm_id"] == "old_safe_nominal_preentry_control"
    ]
    primary_success = [row for row in primary if row["result"] == "SUCCESS"]
    control_success = [row for row in control if row["result"] == "SUCCESS"]
    primary_by_id = {row["condition_id"]: row for row in primary_success}
    control_by_id = {row["condition_id"]: row for row in control_success}
    comparable_ids = sorted(primary_by_id.keys() & control_by_id.keys())
    primary_errors = [
        number(primary_by_id[item]["metrics"], "visual_preentry_true_yz_error_mm")
        for item in comparable_ids
    ]
    control_errors = [
        number(control_by_id[item]["metrics"], "visual_preentry_true_yz_error_mm")
        for item in comparable_ids
    ]
    paired_improvements = [
        control_error - primary_error
        for primary_error, control_error in zip(primary_errors, control_errors)
    ]
    full_faults = [row for row in faults if row["arm_id"] == "full_wrist_vision"]
    control_faults = [
        row
        for row in faults
        if row["arm_id"] == "old_safe_nominal_preentry_control"
    ]
    precontact_forbidden_states = {"align_old", "close_old", "release_latch", "extract_old"}
    full_fault_rejections = [
        row
        for row in full_faults
        if "pre-contact control gate" in row["result"]
        and not precontact_forbidden_states.intersection(row["state_sequence"])
        and row["safe"]
    ]
    control_fault_rejections = [
        row
        for row in control_faults
        if "pre-contact control gate" in row["result"]
        and not precontact_forbidden_states.intersection(row["state_sequence"])
        and row["safe"]
    ]
    thresholds = protocol["acceptance_thresholds"]
    statistics_summary = {
        "supported_condition_count": 48,
        "primary_success_count": len(primary_success),
        "old_safe_control_success_count": len(control_success),
        "primary_success_wilson_95": wilson_interval(len(primary_success), 48),
        "old_safe_control_success_wilson_95": wilson_interval(
            len(control_success), 48
        ),
        "comparable_pair_count": len(comparable_ids),
        "primary_median_preentry_error_mm": (
            round(statistics.median(primary_errors), 6) if primary_errors else None
        ),
        "old_safe_control_median_preentry_error_mm": (
            round(statistics.median(control_errors), 6) if control_errors else None
        ),
        "median_paired_preentry_improvement_mm": (
            round(statistics.median(paired_improvements), 6)
            if paired_improvements
            else None
        ),
        "full_visual_fault_precontact_rejection_count": len(full_fault_rejections),
        "old_safe_control_fault_precontact_rejection_count": len(
            control_fault_rejections
        ),
        "unsafe_run_count": sum(not row["safe"] for row in runs),
    }
    acceptance = {
        "all_planned_runs_complete": len(runs) == len(planned),
        "zero_unsafe_runs": statistics_summary["unsafe_run_count"] == 0,
        "primary_supported_success_count": len(primary_success)
        >= int(thresholds["minimum_full_visual_supported_success_count"]),
        "primary_wilson_lower_bound": statistics_summary[
            "primary_success_wilson_95"
        ][0]
        >= float(thresholds["minimum_full_visual_success_wilson_95_lower"]),
        "primary_not_worse_than_old_safe_control_success_count": len(primary_success)
        >= len(control_success),
        "minimum_comparable_pair_count": len(comparable_ids)
        >= int(thresholds["minimum_comparable_pair_count"]),
        "primary_median_preentry_error": bool(primary_errors)
        and statistics.median(primary_errors)
        <= float(thresholds["maximum_full_visual_median_preentry_error_mm"]),
        "paired_median_preentry_improvement": bool(paired_improvements)
        and statistics.median(paired_improvements)
        >= float(thresholds["minimum_median_paired_preentry_improvement_mm"]),
        "all_full_visual_calibration_faults_rejected_precontact": len(
            full_fault_rejections
        )
        == 16,
        "all_old_safe_control_calibration_faults_rejected_precontact": len(
            control_fault_rejections
        )
        == int(
            thresholds[
                "required_old_safe_control_calibration_fault_precontact_rejections"
            ]
        ),
    }
    summary["statistics"] = statistics_summary
    summary["acceptance_gates"] = acceptance
    summary["complete"] = len(runs) == len(planned)
    summary["accepted"] = summary["complete"] and all(acceptance.values())
    write_json(summary_path, summary)
    print(
        f"STEP_28_STATISTICAL_MATRIX: {'PASS' if summary['accepted'] else 'FAIL'}",
        flush=True,
    )
    return 0 if summary["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
