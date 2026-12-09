#!/usr/bin/env python3
"""Run the frozen Step19.17-v9 four-arm 50 mm physical diagnostic."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
import run_step_30_9r2_development_matrix as development  # noqa: E402


PROTOCOL = ROOT / "results/step_19_17_v9_factorized_protocol.json"
AUDIT = ROOT / "results/step_19_17_v9_factorized_protocol_audit.json"
MARKER = ROOT / "results/step_19_17_v9_factorized_execution_marker.json"
RAW = ROOT / "results/step_19_17_v9_factorized_raw"
SUMMARY = ROOT / "results/step_19_17_v9_factorized_matrix.json"


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def write(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def command(case: dict, output: Path, max_steps: int) -> list[str]:
    cmd = development.command(case, output, max_steps)
    cmd[1] = str(ROOT / case["controller"])
    return cmd


def number(value: str) -> float | None:
    try:
        result = float(value)
    except ValueError:
        return None
    return result if math.isfinite(result) else None


def diagnostic_marker(text: str) -> dict[str, object]:
    matches = re.findall(
        r"STEP19_17_V9_FACTORIAL_RESULT: outcome=([^,]+), state=([^,]+), "
        r"travel_mm=([^,]+), max_y_minus_n=([^,]+), max_y_plus_n=([^,]+), "
        r"max_wall_n=([^,]+), max_grasp_slip_mm=([^,]+), min_clearance_mm=([^,]+), "
        r"full_task_success_claim=False",
        text,
    )
    if not matches:
        return {"present": False}
    outcome, state, travel, y_minus, y_plus, wall, slip, clearance = matches[-1]
    return {
        "present": True,
        "outcome": outcome,
        "state": state,
        "travel_mm": number(travel),
        "max_y_minus_n": number(y_minus),
        "max_y_plus_n": number(y_plus),
        "max_wall_n": number(wall),
        "max_grasp_slip_mm": number(slip),
        "min_clearance_mm": number(clearance),
    }


def outcome_class(result: str, marker: dict[str, object]) -> str:
    if result.startswith("FAILED - STEP19_17_V9_DIAGNOSTIC_COMPLETE:") and marker.get("outcome") == "diagnostic_complete_50mm":
        return "diagnostic_complete_50mm"
    if "geometrically crossed the guide boundary during contact closing" in result:
        return "close_guide_crossing"
    if "Unsafe sustained guide contact during old-battery extraction" in result:
        return "extract_force_failure"
    if "geometrically crossed the guide boundary during extraction" in result:
        return "extract_guide_crossing"
    return "other_failure"


def evaluate(case: dict, return_code: int | None, timed_out: bool, result: str, text: str, output: Path) -> dict[str, object]:
    marker = diagnostic_marker(text)
    outcome = outcome_class(result, marker)
    header = re.findall(
        r"STEP19_17_V9_FACTORIZED_DIAGNOSTIC: arm=([^,]+), mechanical_y_bias_mm=([^,]+), "
        r"mechanical_roll_bias_deg=([^,]+), diagnostic_travel_mm=([^,]+)",
        text,
    )
    runtime = header[-1] if header else None
    runtime_identity = bool(
        runtime
        and runtime[0] == case["factor_arm"]
        and math.isclose(float(runtime[1]), float(case["mechanical_y_bias_mm"]), abs_tol=1e-6)
        and math.isclose(float(runtime[2]), float(case["mechanical_roll_bias_deg"]), abs_tol=1e-6)
        and math.isclose(float(runtime[3]), 50.0, abs_tol=1e-6)
    )
    inference_path = output.parent / f"{output.name}_old_inference/step_23_7_wrist_old_battery_multiview_shadow.json"
    inference = load(inference_path) if inference_path.is_file() else {}
    truth = inference.get("truth_isolation") or {}
    datum = inference.get("step_24_3_bay_datum_estimate") or {}
    metrics = development.base.parse_metrics(text)
    forbidden_zero = all(
        development.base.number(metrics, key, -1.0) == 0.0
        for key in development.base.FORBIDDEN_CONTACT_KEYS
    )
    recognized = outcome != "other_failure"
    marker_consistent = bool(
        marker.get("present")
        and (
            outcome != "diagnostic_complete_50mm"
            or (
                marker.get("travel_mm") is not None
                and 50.0 <= float(marker["travel_mm"]) <= 55.0
                and marker.get("state") == "extract_old"
            )
        )
    )
    safe = bool(not development.exact_unsafe(text) and forbidden_zero and outcome == "diagnostic_complete_50mm")
    valid = bool(
        not timed_out
        and return_code is not None
        and recognized
        and marker_consistent
        and runtime_identity
        and "STEP19_17_V7_ENTRY_ANCHOR_SLOW_AXIAL:" in text
        and inference_path.is_file()
        and datum.get("accepted") is True
        and truth.get("inference_opened_audit_file") is False
        and truth.get("runtime_object_pose_used") is False
        and truth.get("projected_target_used") is False
        and forbidden_zero
    )
    return {
        "outcome_class": outcome,
        "diagnostic": marker,
        "runtime_bias_identity": runtime_identity,
        "v7_configuration_loaded": "STEP19_17_V7_ENTRY_ANCHOR_SLOW_AXIAL:" in text,
        "visual_gate_accepted": datum.get("accepted"),
        "truth_isolation": {
            "inference_opened_audit_file": truth.get("inference_opened_audit_file"),
            "runtime_object_pose_used": truth.get("runtime_object_pose_used"),
            "projected_target_used": truth.get("projected_target_used"),
        },
        "old_inference_path": inference_path.relative_to(ROOT).as_posix() if inference_path.is_file() else None,
        "old_inference_sha256": development.sha256(inference_path) if inference_path.is_file() else None,
        "metrics": metrics,
        "contacts": development.contacts(text),
        "six_forbidden_contacts_zero": forbidden_zero,
        "valid_run": valid,
        "safe": safe,
    }


def summarize(payload: dict, protocol: dict) -> None:
    rows = payload["runs"]
    by_arm = {}
    for arm in ("original", "y_neutral", "roll_neutral", "both_neutral"):
        arm_rows = [row for row in rows if row["factor_arm"] == arm]
        by_arm[arm] = {
            "completed_rows": len(arm_rows),
            "diagnostic_complete_50mm": sum(row["outcome_class"] == "diagnostic_complete_50mm" for row in arm_rows),
            "close_guide_crossing": sum(row["outcome_class"] == "close_guide_crossing" for row in arm_rows),
            "extract_force_failure": sum(row["outcome_class"] == "extract_force_failure" for row in arm_rows),
            "extract_guide_crossing": sum(row["outcome_class"] == "extract_guide_crossing" for row in arm_rows),
            "valid": sum(row["valid_run"] for row in arm_rows),
            "safe": sum(row["safe"] for row in arm_rows),
            "maximum_wall_n": max([float(row["diagnostic"]["max_wall_n"]) for row in arm_rows if row["diagnostic"].get("max_wall_n") is not None], default=None),
            "maximum_grasp_slip_mm": max([float(row["diagnostic"]["max_grasp_slip_mm"]) for row in arm_rows if row["diagnostic"].get("max_grasp_slip_mm") is not None], default=None),
        }
    exact_pairs = True
    for condition in {row["condition_id"] for row in rows}:
        pair = [row for row in rows if row["condition_id"] == condition]
        exact_pairs = exact_pairs and len(pair) == 4 and len({row["factor_arm"] for row in pair}) == 4 and len({row["seed"] for row in pair}) == 1 and len({json.dumps(row["arguments"]) for row in pair}) == 1
    payload["aggregate"] = {
        "planned_run_count": 12,
        "completed_run_count": len(rows),
        "valid_run_count": sum(row["valid_run"] for row in rows),
        "safe_diagnostic_complete_count": sum(row["safe"] for row in rows),
        "runtime_bias_identity_count": sum(row["runtime_bias_identity"] for row in rows),
        "exact_four_arm_pairs": exact_pairs,
        "by_arm": by_arm,
    }
    payload["complete"] = len(rows) == 12
    payload["interpretable"] = bool(payload["complete"] and exact_pairs and all(row["valid_run"] for row in rows))
    payload["status"] = "complete_interpretable" if payload["interpretable"] else "complete_invalid" if payload["complete"] else "partial"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    protocol = load(PROTOCOL)
    audit = load(AUDIT)
    if not audit["passed"] or audit["protocol_sha256"] != development.sha256(PROTOCOL):
        raise RuntimeError("stale v9 factorized protocol audit")
    for row in protocol["frozen_inputs"] + protocol["frozen_sources"]:
        path = ROOT / row["path"]
        if not path.is_file() or development.sha256(path) != row["sha256"] or path.stat().st_size != row["bytes"]:
            raise RuntimeError(f"frozen v9 input changed: {row['path']}")
    if args.prepare_only:
        for case in protocol["cases"]:
            print(" ".join(command(case, RAW / case["case_id"], protocol["execution"]["max_steps"])))
        print("STEP_19_17_V9_FACTORIZED_PREPARE: PASS (12 commands)")
        return 0
    if not MARKER.exists():
        if RAW.exists() or SUMMARY.exists():
            raise FileExistsError("v9 output exists without marker")
        write(MARKER, {
            "schema": "step_19_17_v9_factorized_execution_marker_v1",
            "opened_at_utc": datetime.now(timezone.utc).isoformat(),
            "protocol_sha256": development.sha256(PROTOCOL),
            "completed_case_rerun_forbidden": True,
        })
    elif not args.resume:
        raise FileExistsError("v9 factorized diagnostic opened; use --resume for absent cases only")
    payload = {
        "schema": "step_19_17_v9_factorized_matrix_v1",
        "date": "2026-08-26",
        "protocol_sha256": development.sha256(PROTOCOL),
        "runs": [],
        "status": "partial",
    }
    if SUMMARY.exists():
        payload = load(SUMMARY)
        if payload["protocol_sha256"] != development.sha256(PROTOCOL):
            raise RuntimeError("existing v9 matrix belongs to another protocol")
    completed = {row["case_id"] for row in payload["runs"]}
    for index, case in enumerate(protocol["cases"], start=1):
        if case["case_id"] in completed:
            print(f"[{index}/12] {case['case_id']}: immutable row retained", flush=True)
            continue
        output = RAW / case["case_id"]
        output.mkdir(parents=True, exist_ok=False)
        cmd = command(case, output, protocol["execution"]["max_steps"])
        console = output / "console.log"
        started = time.monotonic()
        with console.open("x") as stream:
            return_code, timed_out, text = development.base.stream_process(cmd, stream, protocol["execution"]["timeout_s"])
        result = (re.findall(r"^RESULT:\s+(.+)$", text, re.M) or ["MISSING"])[-1]
        evaluation = evaluate(case, return_code, timed_out, result, text, output)
        payload["runs"].append({
            **case,
            "command": cmd,
            "return_code": return_code,
            "timed_out": timed_out,
            "elapsed_s": round(time.monotonic() - started, 3),
            "result": result,
            "console_log": console.relative_to(ROOT).as_posix(),
            "console_sha256": development.sha256(console),
            **evaluation,
        })
        summarize(payload, protocol)
        write(SUMMARY, payload)
        print(
            f"[{index}/12] {case['condition_id']} / {case['factor_arm']}: "
            f"{evaluation['outcome_class']}; valid={evaluation['valid_run']}; safe={evaluation['safe']}",
            flush=True,
        )
    summarize(payload, protocol)
    write(SUMMARY, payload)
    print(f"STEP_19_17_V9_FACTORIZED: {payload['status'].upper()} (12/12)")
    return 0 if payload["interpretable"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
