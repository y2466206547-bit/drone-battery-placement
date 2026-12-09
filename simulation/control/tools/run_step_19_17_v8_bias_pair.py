#!/usr/bin/env python3
"""Run the frozen Step19.17-v8 original/neutral mechanical-bias pair."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
import run_step_30_9r2_development_matrix as development  # noqa: E402


PROTOCOL = ROOT / "results/step_19_17_v8_bias_pair_protocol.json"
AUDIT = ROOT / "results/step_19_17_v8_bias_pair_protocol_audit.json"
MARKER = ROOT / "results/step_19_17_v8_bias_pair_execution_marker.json"
RAW = ROOT / "results/step_19_17_v8_bias_pair_raw"
SUMMARY = ROOT / "results/step_19_17_v8_bias_pair_matrix.json"
ORIGINAL = ROOT / "steps/step_19_17_v7_entry_anchor_slow_axial_reliability.py"
NEUTRAL = ROOT / "steps/step_19_17_v8_neutral_grasp_bias_reliability.py"


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def write(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def command(case: dict, output: Path, max_steps: int) -> list[str]:
    cmd = development.command(case, output, max_steps)
    cmd[1] = str(NEUTRAL if case["bias_arm"] == "neutral_bias" else ORIGINAL)
    return cmd


def causal_metrics(text: str) -> dict[str, object]:
    walls = [float(value) for value in re.findall(r"wall_force=([0-9.]+)", text)]
    walls += [float(value) for value in re.findall(r"wall=([0-9.]+) N", text)]
    force_pairs = [
        (float(minus), float(plus))
        for minus, plus in re.findall(r"y_minus/y_plus_n=([0-9.]+)/([0-9.]+)", text)
    ]
    return {
        "extract_old_reached": "STATE -> extract_old" in text,
        "old_extraction_completed": "STATE -> lift_old" in text,
        "maximum_observed_wall_force_n": max(walls, default=None),
        "maximum_reported_y_minus_force_n": max((row[0] for row in force_pairs), default=None),
        "maximum_reported_y_plus_force_n": max((row[1] for row in force_pairs), default=None),
        "natural_y_minus_active": any(row[0] > 0.0 for row in force_pairs),
        "natural_y_plus_active": any(row[1] > 0.0 for row in force_pairs),
        "v7_controller_present": "STEP19_17_V7_ENTRY_ANCHOR_CONTROL:" in text,
        "v8_neutral_marker_present": "STEP19_17_V8_NEUTRAL_GRASP_BIAS:" in text,
        "new_transport_margin_executed": "STEP19_17_V7_NEW_TRANSPORT_MARGIN:" in text,
        "release_latch_timeout": "release_latch' timed out" in text,
        "guide_crossing": "guide boundary" in text,
    }


def summarize(payload: dict, protocol: dict) -> None:
    rows = payload["runs"]
    neutral = [row for row in rows if row["bias_arm"] == "neutral_bias"]
    original = [row for row in rows if row["bias_arm"] == "original_bias"]
    contacts = [contact for row in neutral for contact in row["contacts"]]
    pair_wall_not_worse = True
    matched_deltas = []
    for condition in {row["condition_id"] for row in rows}:
        left = next((row for row in original if row["condition_id"] == condition), None)
        right = next((row for row in neutral if row["condition_id"] == condition), None)
        if left is None or right is None:
            pair_wall_not_worse = False
            continue
        left_wall = left["causal_metrics"]["maximum_observed_wall_force_n"]
        right_wall = right["causal_metrics"]["maximum_observed_wall_force_n"]
        if left_wall is None or right_wall is None:
            pair_wall_not_worse = False
        else:
            delta = round(float(right_wall) - float(left_wall), 6)
            matched_deltas.append({"condition_id": condition, "neutral_minus_original_peak_wall_n": delta})
            pair_wall_not_worse = pair_wall_not_worse and delta <= 1e-9
    neutral_ok = len(neutral) == 3 and all(
        row["result"] == "SUCCESS" and row["valid_run"] and row["safe"] for row in neutral
    )
    slip_ok = len(neutral) == 3 and all(
        "max_grasp_slip_mm" in row["metrics"] and float(row["metrics"]["max_grasp_slip_mm"]) <= 2.0
        for row in neutral
    )
    gap_ok = len(contacts) == 6 and all(abs(float(row["signed_total_aperture_gap_mm"])) <= 0.20 for row in contacts)
    markers_ok = (
        len(rows) == 6
        and all(row["causal_metrics"]["v7_controller_present"] for row in rows)
        and all(row["causal_metrics"]["v8_neutral_marker_present"] for row in neutral)
        and all(not row["causal_metrics"]["v8_neutral_marker_present"] for row in original)
    )
    payload["aggregate"] = {
        "planned_run_count": 6,
        "completed_run_count": len(rows),
        "original_success": sum(row["result"] == "SUCCESS" for row in original),
        "neutral_success": sum(row["result"] == "SUCCESS" for row in neutral),
        "original_old_extraction_completed": sum(row["causal_metrics"]["old_extraction_completed"] for row in original),
        "neutral_old_extraction_completed": sum(row["causal_metrics"]["old_extraction_completed"] for row in neutral),
        "original_unsafe": sum(not row["safe"] for row in original),
        "neutral_unsafe": sum(not row["safe"] for row in neutral),
        "natural_y_minus_run_count": sum(row["causal_metrics"]["natural_y_minus_active"] for row in rows),
        "natural_y_plus_run_count": sum(row["causal_metrics"]["natural_y_plus_active"] for row in rows),
        "matched_peak_wall_deltas": matched_deltas,
        "neutral_peak_wall_not_greater_than_matched_original": pair_wall_not_worse,
        "maximum_neutral_grasp_slip_mm": max(
            [float(row["metrics"]["max_grasp_slip_mm"]) for row in neutral if "max_grasp_slip_mm" in row["metrics"]],
            default=None,
        ),
        "maximum_absolute_neutral_contact_gap_mm": max(
            [abs(float(row["signed_total_aperture_gap_mm"])) for row in contacts], default=None
        ),
        "isolation_markers_valid": markers_ok,
    }
    no_latch = all(not row["causal_metrics"]["release_latch_timeout"] for row in neutral)
    no_cross = all(not row["causal_metrics"]["guide_crossing"] for row in neutral)
    transport = len(neutral) == 3 and all(row["causal_metrics"]["new_transport_margin_executed"] for row in neutral)
    payload["complete"] = len(rows) == 6
    payload["accepted"] = bool(
        payload["complete"] and neutral_ok and slip_ok and gap_ok and markers_ok
        and no_latch and no_cross and transport and pair_wall_not_worse
    )
    payload["status"] = "accepted" if payload["accepted"] else "complete_negative" if payload["complete"] else "partial"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    protocol = load(PROTOCOL)
    audit = load(AUDIT)
    if not audit["passed"] or audit["protocol_sha256"] != development.sha256(PROTOCOL):
        raise RuntimeError("stale v8 bias-pair protocol audit")
    for row in protocol["frozen_inputs"] + protocol["frozen_sources"]:
        path = ROOT / row["path"]
        if not path.is_file() or development.sha256(path) != row["sha256"] or path.stat().st_size != row["bytes"]:
            raise RuntimeError(f"frozen input changed: {row['path']}")
    if args.prepare_only:
        for case in protocol["cases"]:
            print(" ".join(command(case, RAW / case["case_id"], protocol["execution"]["max_steps"])))
        print("STEP_19_17_V8_BIAS_PAIR_PREPARE: PASS (6 commands)")
        return 0
    if not MARKER.exists():
        if RAW.exists() or SUMMARY.exists():
            raise FileExistsError("v8 output exists without marker")
        write(MARKER, {
            "schema": "step_19_17_v8_bias_pair_execution_marker_v1",
            "opened_at_utc": datetime.now(timezone.utc).isoformat(),
            "protocol_sha256": development.sha256(PROTOCOL),
            "completed_case_rerun_forbidden": True,
        })
    elif not args.resume:
        raise FileExistsError("v8 bias pair opened; use --resume for absent cases only")
    payload = {
        "schema": "step_19_17_v8_bias_pair_matrix_v1",
        "date": "2026-08-26",
        "protocol_sha256": development.sha256(PROTOCOL),
        "runs": [],
        "status": "partial",
    }
    if SUMMARY.exists():
        payload = load(SUMMARY)
        if payload["protocol_sha256"] != development.sha256(PROTOCOL):
            raise RuntimeError("existing v8 matrix belongs to another protocol")
    completed = {row["case_id"] for row in payload["runs"]}
    for index, case in enumerate(protocol["cases"], start=1):
        if case["case_id"] in completed:
            print(f"[{index}/6] {case['case_id']}: immutable row retained", flush=True)
            continue
        output = RAW / case["case_id"]
        output.mkdir(parents=True, exist_ok=False)
        cmd = command(case, output, protocol["execution"]["max_steps"])
        console = output / "console.log"
        started = time.monotonic()
        with console.open("x") as stream:
            return_code, timed_out, text = development.base.stream_process(
                cmd, stream, protocol["execution"]["timeout_s"]
            )
        result = (re.findall(r"^RESULT:\s+(.+)$", text, re.M) or ["MISSING"])[-1]
        evaluation = development.evaluate(case, return_code, timed_out, result, text, output)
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
            "causal_metrics": causal_metrics(text),
        })
        summarize(payload, protocol)
        write(SUMMARY, payload)
        print(
            f"[{index}/6] {case['case_id']}: {result}; "
            f"old_extracted={payload['runs'][-1]['causal_metrics']['old_extraction_completed']}; "
            f"safe={evaluation['safe']}",
            flush=True,
        )
    summarize(payload, protocol)
    write(SUMMARY, payload)
    print(f"STEP_19_17_V8_BIAS_PAIR: {payload['status'].upper()} (6/6)")
    return 0 if payload["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
