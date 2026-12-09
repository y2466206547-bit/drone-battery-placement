#!/usr/bin/env python3
"""Run the frozen three-condition Step-27.1 zero-penetration validation.

Step 27 evaluates the old-pack removal safety loop, so the new-pack branch uses
the analytical visual correction from Step 23.  The optional Step-26 learned
arbiter is deliberately not requested: an out-of-distribution rejection is a
valid Step-26 fallback and must not turn a physically successful Step-27 run
into a false failure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
from typing import Any, TextIO


ROOT = Path(__file__).resolve().parents[1]
ISAAC_PYTHON = Path("/home/roboticlab/isaacsim/python.sh")
CONTROLLER = ROOT / "pick_place_ik.py"
OLD_INFERENCE = ROOT / "tools/step_23_7_wrist_old_battery_multiview_shadow.py"
OLD_REFERENCE_DIR = ROOT / "results/step_23_7_wrist_old_multiview_probe_nominal"
RAW_ROOT = ROOT / "results/step_27_1_zero_penetration_formal_raw"
SUMMARY_PATH = ROOT / "results/step_27_1_zero_penetration_validation.json"

CASES = (
    {
        "condition_id": "nominal",
        "seed": 270001,
        "bay_body_translation_error_mm": [0.0, 0.0, 0.0],
    },
    {
        "condition_id": "y_negative_z_positive",
        "seed": 265203,
        "bay_body_translation_error_mm": [0.0, -0.45, 0.10],
    },
    {
        "condition_id": "y_positive_z_negative",
        "seed": 270002,
        "bay_body_translation_error_mm": [0.0, 0.45, -0.10],
    },
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        action="append",
        choices=tuple(case["condition_id"] for case in CASES),
        help="Run only the named case; repeat to select more than one.",
    )
    parser.add_argument("--max-steps", type=int, default=40000)
    parser.add_argument("--timeout-s", type=int, default=240)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument(
        "--reevaluate-existing",
        action="store_true",
        help="Recompute acceptance from immutable existing run logs without rerunning Isaac Sim.",
    )
    return parser.parse_args()


def command_for(case: dict[str, Any], output: Path, max_steps: int) -> list[str]:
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
        "--enable-wrist-old-grasp-visual-gate",
        "--enable-wrist-old-bay-datum-correction",
        "--enable-wrist-empty-bay-route-observation",
        "--wrist-empty-bay-runtime-output",
        str(output / "step_26_runtime.json"),
        "--enable-wrist-empty-bay-visual-preentry-correction",
        "--robustness-sample-seed",
        str(case["seed"]),
        "--bay-body-translation-error-mm",
        *(f"{float(value):.6g}" for value in case["bay_body_translation_error_mm"]),
    ]


def parse_metrics(text: str) -> dict[str, float | int | str]:
    lines = re.findall(r"^RESULT_METRICS\s+(.+)$", text, re.MULTILINE)
    values: dict[str, float | int | str] = {}
    if not lines:
        return values
    for item in lines[-1].split():
        if "=" not in item:
            continue
        key, raw = item.split("=", 1)
        try:
            number = float(raw)
        except ValueError:
            values[key] = raw
        else:
            values[key] = int(number) if number.is_integer() else number
    return values


def should_echo(line: str) -> bool:
    return bool(
        line.startswith("STATE ->")
        or "old-pack zero-penetration precenter" in line
        or "horizontal extraction clear" in line
        or "minimum old-battery guide clearances" in line
        or line.startswith("RESULT:")
    )


def stream_process(
    command: list[str], log_file: TextIO, timeout_s: int
) -> tuple[int | None, bool, str]:
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        bufsize=1,
    )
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


def acceptance(metrics: dict[str, Any], result: str, text: str) -> dict[str, bool]:
    def number(name: str, fallback: float = float("inf")) -> float:
        value = metrics.get(name, fallback)
        return float(value) if isinstance(value, (int, float)) else fallback

    return {
        "complete_task_success": result == "SUCCESS",
        "strictly_positive_old_guide_clearance": number("min_old_clearance_mm") > 0.0,
        "old_load_transfer_executed": number(
            "old_extraction_load_transfer_executed", 0.0
        ) == 1.0,
        "old_visual_gate_executed": number(
            "wrist_old_grasp_visual_gate_executed", 0.0
        ) == 1.0,
        "no_battery_carrier_collision": number("max_battery_carrier_force_n") <= 1.0,
        "no_gripper_carrier_collision": number("max_gripper_carrier_force_n") <= 1.0,
        "no_robot_carrier_collision": number("max_robot_carrier_force_n") <= 1.0,
        "old_support_force_below_hard_limit": number(
            "max_old_extraction_support_force_n"
        ) < 20.0,
        "no_unsafe_or_crossing_failure_text": not bool(
            re.search(
                r"Unsafe .*contact|geometrically crossed",
                text,
                re.IGNORECASE,
            )
        ),
    }


def reevaluate_existing() -> int:
    if not SUMMARY_PATH.is_file():
        raise FileNotFoundError(SUMMARY_PATH)
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    for row in summary.get("runs", []):
        log_path = ROOT / str(row["output_directory"]) / "run.log"
        text = log_path.read_text(encoding="utf-8")
        result_lines = re.findall(r"RESULT:\s+([^\r\n]+)", text)
        result = result_lines[-1] if result_lines else "MISSING"
        metrics = parse_metrics(text)
        gates = acceptance(metrics, result, text)
        row["result"] = result
        row["metrics"] = metrics
        row["acceptance_gates"] = gates
        row["accepted"] = (
            row.get("return_code") == 0
            and not row.get("timed_out", False)
            and all(gates.values())
        )
    summary["runner_sha256"] = sha256(Path(__file__).resolve())
    summary["complete"] = len(summary.get("runs", [])) == int(
        summary.get("planned_case_count", -1)
    )
    summary["accepted"] = summary["complete"] and all(
        row["accepted"] for row in summary["runs"]
    )
    summary["acceptance_reevaluated_from_saved_logs"] = True
    write_json(SUMMARY_PATH, summary)
    print(
        "STEP_27_1_ZERO_PENETRATION_REEVALUATION: "
        f"{'PASS' if summary['accepted'] else 'FAIL'}"
    )
    return 0 if summary["accepted"] else 1


def main() -> int:
    args = parse_args()
    selected = [case for case in CASES if not args.case or case["condition_id"] in args.case]
    if args.prepare_only:
        for case in selected:
            output = RAW_ROOT / case["condition_id"] / "run_001"
            print(" ".join(command_for(case, output, args.max_steps)))
        print(f"STEP_27_1_PREPARE: PASS ({len(selected)} cases)")
        return 0
    if args.reevaluate_existing:
        return reevaluate_existing()
    if RAW_ROOT.exists() or SUMMARY_PATH.exists():
        raise FileExistsError("Refusing to overwrite frozen Step-27.1 formal evidence")

    summary: dict[str, Any] = {
        "schema": "step_27_1_zero_penetration_validation_v1",
        "date": "2026-08-02",
        "scope": "old_battery_removal_zero_penetration_safety_closed_loop",
        "new_pack_control": "step_23_analytical_visual_correction",
        "step_26_learned_arbiter_requested": False,
        "controller_sha256": sha256(CONTROLLER),
        "old_multiview_inference_sha256": sha256(OLD_INFERENCE),
        "runner_sha256": sha256(Path(__file__).resolve()),
        "planned_case_count": len(selected),
        "runs": [],
        "complete": False,
        "accepted": False,
    }
    write_json(SUMMARY_PATH, summary)
    for index, case in enumerate(selected, start=1):
        condition_id = str(case["condition_id"])
        output = RAW_ROOT / condition_id / "run_001"
        output.mkdir(parents=True, exist_ok=False)
        command = command_for(case, output, args.max_steps)
        print(f"[{index}/{len(selected)}] Step 27.1 {condition_id}", flush=True)
        started = time.monotonic()
        with (output / "run.log").open("w", encoding="utf-8") as log_file:
            return_code, timed_out, text = stream_process(
                command, log_file, args.timeout_s
            )
        result_lines = re.findall(r"RESULT:\s+([^\r\n]+)", text)
        result = result_lines[-1] if result_lines else "MISSING"
        metrics = parse_metrics(text)
        gates = acceptance(metrics, result, text)
        row = {
            **case,
            "output_directory": output.relative_to(ROOT).as_posix(),
            "command": command,
            "return_code": return_code,
            "timed_out": timed_out,
            "elapsed_s": round(time.monotonic() - started, 3),
            "result": result,
            "metrics": metrics,
            "acceptance_gates": gates,
            "accepted": return_code == 0 and not timed_out and all(gates.values()),
        }
        summary["runs"].append(row)
        write_json(SUMMARY_PATH, summary)
        print(
            f"  accepted={row['accepted']} result={result} "
            f"min_old_clearance_mm={metrics.get('min_old_clearance_mm')}",
            flush=True,
        )
    summary["complete"] = len(summary["runs"]) == len(selected)
    summary["accepted"] = summary["complete"] and all(
        row["accepted"] for row in summary["runs"]
    )
    write_json(SUMMARY_PATH, summary)
    print(
        f"STEP_27_1_ZERO_PENETRATION_VALIDATION: "
        f"{'PASS' if summary['accepted'] else 'FAIL'}",
        flush=True,
    )
    return 0 if summary["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
