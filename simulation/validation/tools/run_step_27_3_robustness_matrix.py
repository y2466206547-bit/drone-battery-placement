#!/usr/bin/env python3
"""Run the frozen Step-27.3 final-controller robustness matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import time
from typing import Any, TextIO


ROOT = Path(__file__).resolve().parents[1]
ISAAC_PYTHON = Path("/home/roboticlab/isaacsim/python.sh")
CONTROLLER = ROOT / "pick_place_ik.py"
OLD_REFERENCE_DIR = (
    ROOT
    / "results/step_27_2_gui_visual_review/headless_full_safety_audit"
)
DEFAULT_PROTOCOL = ROOT / "results/step_27_3_robustness_protocol.json"
DEFAULT_RAW_ROOT = ROOT / "results/step_27_3_robustness_formal_raw"
DEFAULT_SUMMARY = ROOT / "results/step_27_3_robustness_validation.json"
FORBIDDEN_CONTACT_KEYS = (
    "max_gripper_bay_force_n",
    "max_battery_carrier_force_n",
    "max_gripper_carrier_force_n",
    "max_robot_carrier_force_n",
    "max_gripper_workcell_force_n",
    "max_robot_workcell_force_n",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--max-steps", type=int, default=40000)
    parser.add_argument("--timeout-s", type=int, default=300)
    parser.add_argument("--prepare-only", action="store_true")
    return parser.parse_args()


def resolve_project_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def command_for(case: dict[str, Any], output: Path, max_steps: int) -> list[str]:
    old_output = output.parent / f"{output.name}_old_inference"
    return [
        str(ISAAC_PYTHON), str(CONTROLLER), "--headless", "--max-steps", str(max_steps),
        "--step-delay", "0.0", "--camera-audit-dir", str(output),
        "--capture-wrist-old-approach-stream", "--wrist-old-nominal-reference-dir",
        str(OLD_REFERENCE_DIR), "--wrist-old-multiview-output", str(old_output),
        "--enable-wrist-old-grasp-visual-gate", "--enable-wrist-old-bay-datum-correction",
        "--enable-wrist-empty-bay-route-observation", "--wrist-empty-bay-runtime-output",
        str(output / "wrist_empty_bay_runtime.json"),
        "--enable-wrist-empty-bay-visual-preentry-correction", "--robustness-sample-seed",
        str(case["seed"]), *(str(value) for value in case.get("arguments", [])),
    ]


def parse_metrics(text: str) -> dict[str, float | int | str]:
    lines = re.findall(r"^RESULT_METRICS\s+(.+)$", text, re.MULTILINE)
    values: dict[str, float | int | str] = {}
    if lines:
        for item in lines[-1].split():
            if "=" not in item:
                continue
            key, raw = item.split("=", 1)
            try:
                number = float(raw)
            except ValueError:
                values[key] = raw
            else:
                if not math.isfinite(number):
                    values[key] = raw
                else:
                    values[key] = int(number) if number.is_integer() else number
    # Safe pre-contact rejection intentionally returns before the complete
    # final report, but the controller always emits this settled, measured
    # contact line first.  Persist it so failure-closure cases still prove all
    # six forbidden contact channels are exactly zero.
    contact_lines = re.findall(
        r"^Full-task forbidden physical contacts:\s+"
        r"gripper_bay=([0-9.]+) N, battery_carrier=([0-9.]+) N, "
        r"gripper_carrier=([0-9.]+) N, robot_carrier=([0-9.]+) N, "
        r"gripper_workcell=([0-9.]+) N, robot_workcell=([0-9.]+) N$",
        text,
        re.MULTILINE,
    )
    if contact_lines:
        values.update(
            {
                name: float(raw)
                for name, raw in zip(
                    FORBIDDEN_CONTACT_KEYS, contact_lines[-1]
                )
            }
        )
    return values


def number(metrics: dict[str, Any], name: str, fallback: float = float("inf")) -> float:
    value = metrics.get(name, fallback)
    return float(value) if isinstance(value, (int, float)) else fallback


def state_sequence(text: str) -> list[str]:
    return re.findall(r"^STATE ->\s+([A-Za-z0-9_]+)", text, re.MULTILINE)


def forbidden_contacts_zero(metrics: dict[str, Any]) -> bool:
    return all(number(metrics, key, -1.0) == 0.0 for key in FORBIDDEN_CONTACT_KEYS)


def acceptance(
    case: dict[str, Any], metrics: dict[str, Any], result: str, text: str,
    thresholds: dict[str, Any], states: list[str], return_code: int | None,
    timed_out: bool,
) -> dict[str, bool]:
    unsafe_text = bool(re.search(r"Unsafe .*contact|geometrically crossed|intersects", text, re.I))
    if (
        case["expected_behavior"] == "safe_pregrasp_rejection"
        or (
            case["expected_behavior"]
            == "safe_full_swap_or_pregrasp_rejection"
            and result != "SUCCESS"
        )
    ):
        # The controller evaluates the visual gate immediately after changing
        # the logical state label to descend_old and before commanding any
        # downward motion.  Reaching that label is therefore safe; reaching a
        # subsequent manipulation state is not.
        forbidden_states = {"align_old", "close_old", "release_latch", "extract_old"}
        return {
            "process_completed_without_timeout": return_code is not None and not timed_out,
            "expected_failure_result": result == (
                "FAILED - Wrist old-battery multiview localization did not "
                "satisfy the pre-contact control gate"
            ),
            "rejected_before_old_pack_contact": not bool(forbidden_states.intersection(states)),
            "no_unsafe_failure_text": not unsafe_text,
            "all_forbidden_contacts_zero": forbidden_contacts_zero(metrics),
        }
    return {
        "process_returned_successfully": return_code == 0 and not timed_out,
        "complete_task_success": result == "SUCCESS",
        "strictly_positive_old_combined_clearance": number(metrics, "min_old_clearance_mm")
        > float(thresholds["minimum_old_combined_clearance_mm_strictly_greater_than"]),
        "old_wall_margin": number(metrics, "min_old_wall_clearance_mm", -1.0)
        >= float(thresholds["minimum_old_wall_clearance_mm"]),
        "strictly_positive_old_vertical_clearance": number(metrics, "min_old_vertical_clearance_mm")
        > float(thresholds["minimum_old_vertical_clearance_mm_strictly_greater_than"]),
        "old_wall_force_bounded": number(metrics, "max_old_extraction_wall_force_n")
        <= float(thresholds["maximum_old_wall_force_instantaneous_n"]),
        "old_support_force_bounded": number(metrics, "max_old_extraction_support_force_n")
        < float(thresholds["maximum_old_support_force_n_strictly_less_than"]),
        "load_transfer_executed": number(metrics, "old_extraction_load_transfer_executed", 0.0) == 1.0,
        "old_visual_gate_executed": number(metrics, "wrist_old_grasp_visual_gate_executed", 0.0) == 1.0,
        "grasp_slip_bounded": number(metrics, "max_grasp_slip_mm")
        <= float(thresholds["maximum_grasp_slip_mm"]),
        "all_forbidden_contacts_zero": forbidden_contacts_zero(metrics),
        "strictly_positive_new_clearance": number(metrics, "min_new_clearance_mm")
        > float(thresholds["minimum_new_insertion_clearance_mm_strictly_greater_than"]),
        "new_lateral_force_zero": number(metrics, "max_lateral_force_n", -1.0)
        <= float(thresholds["maximum_new_insertion_lateral_force_n"]),
        "new_axial_force_bounded": number(metrics, "max_axial_force_n")
        <= float(thresholds["maximum_new_insertion_axial_force_n"]),
        "insertion_completion_mode_valid": metrics.get(
            "insertion_completion_mode"
        ) in {"force_band", "contact_qualified_geometry"},
        "new_battery_seated": number(metrics, "new_battery_seated", 0.0) == 1.0,
        "camera_platform_clearance": number(metrics, "min_camera_platform_clearance_mm", -1.0)
        >= float(thresholds["minimum_camera_platform_clearance_mm"]),
        "visible_robot_workcell_clearance": number(metrics, "min_visible_robot_workcell_clearance_mm", -1.0)
        >= float(thresholds["minimum_visible_robot_workcell_clearance_mm"]),
        "released_old_battery_clearance": number(metrics, "min_released_old_battery_visible_clearance_mm", -1.0)
        > float(thresholds["minimum_released_old_battery_visible_clearance_mm_strictly_greater_than"]),
        "no_unsafe_failure_text": not unsafe_text,
    }


def should_echo(line: str) -> bool:
    return line.startswith("STATE ->") or line.startswith("RESULT:") or "geometrically crossed" in line


def stream_process(command: list[str], log_file: TextIO, timeout_s: int) -> tuple[int | None, bool, str]:
    process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, errors="replace", bufsize=1)
    assert process.stdout is not None
    started = time.monotonic()
    chunks: list[str] = []
    timed_out = False
    for line in process.stdout:
        chunks.append(line)
        log_file.write(line)
        log_file.flush()
        if should_echo(line):
            print("  " + line.rstrip(), flush=True)
        if time.monotonic() - started > timeout_s:
            timed_out = True
            process.terminate()
            break
    if timed_out:
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    else:
        process.wait()
    return process.returncode, timed_out, "".join(chunks)


def main() -> int:
    args = parse_args()
    protocol_path = resolve_project_path(args.protocol)
    raw_root = resolve_project_path(args.raw_root)
    summary_path = resolve_project_path(args.summary)
    protocol = load_json(protocol_path)
    if protocol["controller"]["sha256"] != sha256(CONTROLLER):
        raise AssertionError("Current controller differs from the frozen Step-27.3 protocol")
    if protocol["runner"]["sha256"] != sha256(Path(__file__).resolve()):
        raise AssertionError("Current runner differs from the frozen Step-27.3 protocol")
    cases = [row for row in protocol["cases"] if not args.case or row["condition_id"] in args.case]
    if args.case and len(cases) != len(set(args.case)):
        raise ValueError("One or more requested cases are absent from the frozen protocol")
    if args.prepare_only:
        for row in cases:
            print(" ".join(command_for(row, raw_root / row["condition_id"] / "run_001", args.max_steps)))
        print(f"STEP_27_3_PREPARE: PASS ({len(cases)} cases)")
        return 0
    if raw_root.exists() or summary_path.exists():
        raise FileExistsError("Refusing to overwrite an existing Step-27.3 matrix")
    summary: dict[str, Any] = {
        "schema": "step_27_3_robustness_validation_v1", "date": "2026-08-08",
        "protocol_path": protocol_path.relative_to(ROOT).as_posix(),
        "protocol_sha256": sha256(protocol_path), "controller_sha256": sha256(CONTROLLER),
        "runner_sha256": sha256(Path(__file__).resolve()), "planned_case_count": len(cases),
        "runs": [], "complete": False, "accepted": False,
    }
    write_json(summary_path, summary)
    thresholds = protocol["acceptance_thresholds"]
    for index, row in enumerate(cases, start=1):
        output = raw_root / row["condition_id"] / "run_001"
        output.mkdir(parents=True, exist_ok=False)
        command = command_for(row, output, args.max_steps)
        print(f"[{index}/{len(cases)}] Step 27.3 {row['condition_id']}", flush=True)
        started = time.monotonic()
        with (output / "run.log").open("w", encoding="utf-8") as log_file:
            return_code, timed_out, text = stream_process(command, log_file, args.timeout_s)
        result_lines = re.findall(r"RESULT:\s+([^\r\n]+)", text)
        result = result_lines[-1] if result_lines else "MISSING"
        metrics = parse_metrics(text)
        states = state_sequence(text)
        gates = acceptance(row, metrics, result, text, thresholds, states, return_code, timed_out)
        run = {
            **row, "output_directory": output.relative_to(ROOT).as_posix(), "command": command,
            "return_code": return_code, "timed_out": timed_out,
            "elapsed_s": round(time.monotonic() - started, 3), "result": result,
            "state_sequence": states, "metrics": metrics, "acceptance_gates": gates,
            "accepted": all(gates.values()),
        }
        summary["runs"].append(run)
        write_json(summary_path, summary)
        print(f"  accepted={run['accepted']} result={result} min_old={metrics.get('min_old_clearance_mm')}", flush=True)
    success_runs = [
        row
        for row in summary["runs"]
        if row["result"] == "SUCCESS"
        and row["expected_behavior"]
        in {"safe_full_swap", "safe_full_swap_or_pregrasp_rejection"}
    ]
    nominal = [row for row in success_runs if row["condition_id"] in {"nominal_a", "nominal_repeat"}]
    repeatability = {
        "nominal_repeat_count": len(nominal),
        "identical_success_state_sequence": len({tuple(row["state_sequence"]) for row in success_runs}) == 1,
    }
    if len(nominal) == 2:
        repeatability.update({
            "old_clearance_spread_mm": abs(number(nominal[0]["metrics"], "min_old_clearance_mm") - number(nominal[1]["metrics"], "min_old_clearance_mm")),
            "wall_clearance_spread_mm": abs(number(nominal[0]["metrics"], "min_old_wall_clearance_mm") - number(nominal[1]["metrics"], "min_old_wall_clearance_mm")),
            "support_force_spread_n": abs(number(nominal[0]["metrics"], "max_old_extraction_support_force_n") - number(nominal[1]["metrics"], "max_old_extraction_support_force_n")),
        })
    repeatability["accepted"] = (
        len(nominal) == 2
        and repeatability["identical_success_state_sequence"]
        and repeatability.get("old_clearance_spread_mm", float("inf")) <= float(thresholds["nominal_repeat_max_old_clearance_spread_mm"])
        and repeatability.get("wall_clearance_spread_mm", float("inf")) <= float(thresholds["nominal_repeat_max_wall_clearance_spread_mm"])
        and repeatability.get("support_force_spread_n", float("inf")) <= float(thresholds["nominal_repeat_max_support_force_spread_n"])
    )
    summary["repeatability"] = repeatability
    summary["complete"] = len(summary["runs"]) == len(cases)
    summary["accepted"] = summary["complete"] and all(row["accepted"] for row in summary["runs"]) and bool(repeatability["accepted"])
    write_json(summary_path, summary)
    print(f"STEP_27_3_ROBUSTNESS_MATRIX: {'PASS' if summary['accepted'] else 'FAIL'}", flush=True)
    return 0 if summary["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
