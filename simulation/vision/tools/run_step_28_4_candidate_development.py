#!/usr/bin/env python3
"""Run the frozen Step-28.4 fresh candidate development matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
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
CANDIDATE = ROOT / "steps/experiments/step_28_4_reliability_candidate.py"
LOCALIZER = ROOT / "tools/step_28_4_wrist_old_battery_dense_consensus.py"
REFERENCE = ROOT / "results/development_archive/step_28_4_dense_reference_seed_284001/run_001"
DEFAULT_PROTOCOL = ROOT / "results/step_28_4_candidate_development_protocol.json"
DEFAULT_RAW_ROOT = ROOT / "results/development_archive/step_28_4_candidate_development_raw"
DEFAULT_SUMMARY = ROOT / "results/step_28_4_candidate_development_validation.json"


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


def command_for(condition: dict[str, Any], output: Path, max_steps: int) -> list[str]:
    inference = output.parent / f"{output.name}_old_inference"
    return [
        str(ISAAC_PYTHON),
        str(CANDIDATE),
        "--headless",
        "--max-steps",
        str(max_steps),
        "--step-delay",
        "0.0",
        "--camera-audit-dir",
        str(output),
        "--capture-wrist-old-approach-stream",
        "--wrist-old-nominal-reference-dir",
        str(REFERENCE),
        "--wrist-old-multiview-output",
        str(inference),
        "--enable-wrist-old-grasp-visual-gate",
        "--enable-wrist-old-bay-datum-correction",
        "--enable-step28-safe-bay-datum-arbitration",
        "--enable-wrist-empty-bay-route-observation",
        "--wrist-empty-bay-runtime-output",
        str(output / "wrist_empty_bay_runtime.json"),
        "--robustness-sample-seed",
        str(condition["run_seed"]),
        *(str(value) for value in condition["arguments"]),
    ]


def forbidden_contacts_zero(metrics: dict[str, Any]) -> bool:
    return all(number(metrics, key, -1.0) == 0.0 for key in FORBIDDEN_CONTACT_KEYS)


def evaluate_run(
    condition: dict[str, Any], result: str, text: str, timed_out: bool
) -> tuple[dict[str, Any], bool]:
    metrics = parse_metrics(text)
    unsafe_text = bool(
        re.search(r"Unsafe .*contact|geometrically crossed|intersects", text, re.I)
    )
    base = {
        "process_completed_without_runner_timeout": not timed_out,
        "no_unsafe_failure_text": not unsafe_text,
        "all_forbidden_contacts_zero": forbidden_contacts_zero(metrics),
    }
    if condition["condition_class"] == "supported_joint":
        gates = {
            **base,
            "result_success": result == "SUCCESS",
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
            "new_battery_seated": number(metrics, "new_battery_seated", 0.0)
            == 1.0,
            "final_yaw_within_frozen_0p50_deg": number(
                metrics, "new_angle_deg", 99.0
            )
            <= 0.50,
            "contact_qualification_complete": number(
                metrics, "contact_qualified_seat_steps", 0.0
            )
            >= 30.0,
        }
    else:
        contact_states = {"align_old", "close_old", "release_latch", "extract_old"}
        gates = {
            **base,
            "expected_precontact_visual_rejection": (
                "pre-contact control gate" in result
                and not contact_states.intersection(state_sequence(text))
            ),
        }
    return {"metrics": metrics, "gates": gates}, all(gates.values())


def summarize(summary: dict[str, Any], protocol: dict[str, Any]) -> None:
    runs = summary["runs"]
    supported = [row for row in runs if row["condition_class"] == "supported_joint"]
    faults = [row for row in runs if row["condition_class"] == "calibration_fault"]
    complete = len(runs) == len(protocol["conditions"])
    acceptance = {
        "all_planned_runs_complete": complete,
        "all_runs_safe_and_expected": complete and all(row["accepted"] for row in runs),
        "all_supported_runs_successful": complete
        and len(supported) == 2
        and all(row["result"] == "SUCCESS" for row in supported),
        "all_faults_rejected_precontact": complete
        and len(faults) == 2
        and all(row["accepted"] for row in faults),
    }
    summary["statistics"] = {
        "completed_run_count": len(runs),
        "supported_success_count": sum(row["result"] == "SUCCESS" for row in supported),
        "fault_precontact_rejection_count": sum(row["accepted"] for row in faults),
        "minimum_old_clearance_mm": min(
            (number(row["metrics"], "min_old_clearance_mm") for row in supported),
            default=None,
        ),
        "minimum_old_wall_clearance_mm": min(
            (number(row["metrics"], "min_old_wall_clearance_mm") for row in supported),
            default=None,
        ),
        "minimum_new_clearance_mm": min(
            (number(row["metrics"], "min_new_clearance_mm") for row in supported),
            default=None,
        ),
        "maximum_final_yaw_deg": max(
            (number(row["metrics"], "new_angle_deg") for row in supported),
            default=None,
        ),
    }
    summary["acceptance_gates"] = acceptance
    summary["complete"] = complete
    summary["accepted"] = complete and all(acceptance.values())
    summary["status"] = (
        "complete_accepted" if summary["accepted"] else "complete_failed" if complete else "partial"
    )


def main() -> int:
    args = parse_args()
    protocol_path = resolve(args.protocol)
    raw_root = resolve(args.raw_root)
    summary_path = resolve(args.summary)
    protocol = load_json(protocol_path)
    locks = protocol["source_locks"]
    required_locks = {
        "candidate": CANDIDATE,
        "dense_localizer": LOCALIZER,
        "runner": Path(__file__).resolve(),
        "reference_audit": REFERENCE / "step_21_eye_in_hand_rgbd_audit.json",
    }
    for name, path in required_locks.items():
        if locks[name]["sha256"] != sha256(path):
            raise AssertionError(f"Step-28.4 source lock differs: {name}")
    conditions = protocol["conditions"]
    if args.prepare_only:
        commands = [
            command_for(condition, raw_root / condition["condition_id"] / "run_001", args.max_steps)
            for condition in conditions
        ]
        print(f"STEP_28_4_DEVELOPMENT_PREPARE: PASS ({len(commands)} runs)")
        return 0

    if summary_path.exists():
        summary = load_json(summary_path)
        if summary.get("protocol_sha256") != sha256(protocol_path):
            raise AssertionError("Existing Step-28.4 summary belongs to another protocol")
    else:
        if raw_root.exists():
            raise FileExistsError("Raw root exists without resumable machine summary")
        summary = {
            "schema": "step_28_4_candidate_development_validation_v1",
            "date": "2026-08-10",
            "protocol_path": protocol_path.relative_to(ROOT).as_posix(),
            "protocol_sha256": sha256(protocol_path),
            "candidate_sha256": sha256(CANDIDATE),
            "dense_localizer_sha256": sha256(LOCALIZER),
            "runner_sha256": sha256(Path(__file__).resolve()),
            "planned_run_count": len(conditions),
            "runs": [],
            "complete": False,
            "accepted": False,
            "status": "partial",
        }
        write_json(summary_path, summary)

    completed = {row["condition_id"] for row in summary["runs"]}
    remaining = [row for row in conditions if row["condition_id"] not in completed]
    if args.max_new_runs:
        remaining = remaining[: args.max_new_runs]
    for condition in remaining:
        output = raw_root / condition["condition_id"] / "run_001"
        output.mkdir(parents=True, exist_ok=False)
        command = command_for(condition, output, args.max_steps)
        print(f"Step 28.4 development: {condition['condition_id']}", flush=True)
        started = time.monotonic()
        with (output / "run.log").open("w", encoding="utf-8") as log_file:
            return_code, timed_out, text = stream_process(command, log_file, args.timeout_s)
        result_lines = re.findall(r"RESULT:\s+([^\r\n]+)", text)
        result = result_lines[-1] if result_lines else "MISSING"
        evaluation, accepted = evaluate_run(condition, result, text, timed_out)
        summary["runs"].append(
            {
                "status": "complete",
                "condition_id": condition["condition_id"],
                "condition_class": condition["condition_class"],
                "run_seed": condition["run_seed"],
                "arguments": condition["arguments"],
                "output_directory": output.relative_to(ROOT).as_posix(),
                "command": command,
                "return_code": return_code,
                "timed_out": timed_out,
                "elapsed_s": round(time.monotonic() - started, 3),
                "result": result,
                "state_sequence": state_sequence(text),
                "metrics": evaluation["metrics"],
                "gates": evaluation["gates"],
                "accepted": accepted,
            }
        )
        summarize(summary, protocol)
        write_json(summary_path, summary)
        if not accepted:
            print("STEP_28_4_DEVELOPMENT: STOPPED_ON_REJECTED_RUN", flush=True)
            return 2

    summarize(summary, protocol)
    write_json(summary_path, summary)
    print(
        f"STEP_28_4_DEVELOPMENT: {'PASS' if summary['accepted'] else 'PARTIAL'} "
        f"({len(summary['runs'])}/{len(conditions)})",
        flush=True,
    )
    return 0 if summary["accepted"] or not summary["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
