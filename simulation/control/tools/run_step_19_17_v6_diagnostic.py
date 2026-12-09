#!/usr/bin/env python3
"""Run the frozen single Step19.17-v6 causal diagnostic."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import re
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
import run_step_30_9r2_development_matrix as development  # noqa: E402


PROTOCOL = ROOT / "results/step_19_17_v6_diagnostic_protocol.json"
AUDIT = ROOT / "results/step_19_17_v6_diagnostic_protocol_audit.json"
MARKER = ROOT / "results/step_19_17_v6_diagnostic_execution_marker.json"
RAW = ROOT / "results/step_19_17_v6_diagnostic_raw"
RESULT = ROOT / "results/step_19_17_v6_diagnostic_result.json"
CANDIDATE = ROOT / "steps/step_19_17_v6_command_force_diagnostic.py"


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def sha256(path: Path) -> str:
    return development.sha256(path)


def write(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def command(case: dict, output: Path, max_steps: int) -> list[str]:
    cmd = development.command(case, output, max_steps)
    cmd[1] = str(CANDIDATE)
    cmd.extend(["--step19-17-v6-trace", str(output / "command_force_trace.csv")])
    return cmd


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    protocol = load(PROTOCOL)
    audit = load(AUDIT)
    if not audit["passed"] or audit["protocol_sha256"] != sha256(PROTOCOL):
        raise RuntimeError("stale Step19.17-v6 diagnostic audit")
    for row in protocol["frozen_inputs"] + protocol["frozen_sources"]:
        path = ROOT / row["path"]
        if not path.is_file() or sha256(path) != row["sha256"] or path.stat().st_size != row["bytes"]:
            raise RuntimeError(f"frozen input changed: {row['path']}")
    case = protocol["case"]
    output = RAW / case["case_id"]
    cmd = command(case, output, protocol["execution"]["max_steps"])
    if args.prepare_only:
        print(" ".join(cmd))
        print("STEP_19_17_V6_DIAGNOSTIC_PREPARE: PASS (1 command)")
        return 0
    if MARKER.exists() or RAW.exists() or RESULT.exists():
        raise FileExistsError("v6 diagnostic already opened; rerun forbidden")
    write(MARKER, {
        "schema": "step_19_17_v6_diagnostic_execution_marker_v1",
        "opened_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": sha256(PROTOCOL),
        "completed_case_rerun_forbidden": True,
    })
    output.mkdir(parents=True, exist_ok=False)
    console = output / "console.log"
    start = time.monotonic()
    with console.open("x") as stream:
        return_code, timed_out, text = development.base.stream_process(
            cmd, stream, protocol["execution"]["timeout_s"]
        )
    result_text = (re.findall(r"^RESULT:\s+(.+)$", text, re.M) or ["MISSING"])[-1]
    trace = output / "command_force_trace.csv"
    trace_rows = []
    if trace.is_file():
        with trace.open(newline="") as stream:
            trace_rows = list(csv.DictReader(stream))
    finite = True
    numeric_fields = [
        "battery_x_m", "battery_y_m", "battery_delta_x_m", "battery_delta_y_m",
        "flange_x_m", "flange_y_m", "flange_delta_x_m", "flange_delta_y_m",
        "y_minus_norm_n", "y_plus_norm_n", "wall_force_n", "predicted_parent_y_step_m",
    ]
    try:
        for row in trace_rows:
            for field in numeric_fields:
                value = float(row[field])
                if value != value or value in (float("inf"), float("-inf")):
                    finite = False
    except (KeyError, ValueError):
        finite = False
    sufficient = (
        not timed_out
        and return_code in (0, 1)
        and result_text != "MISSING"
        and len(trace_rows) >= protocol["diagnostic_sufficiency"]["minimum_finite_trace_rows"]
        and finite
        and "STEP19_17_V5_HYSTERETIC_SIDE_FORCE:" in text
        and "STEP19_17_V6_COMMAND_FORCE_DIAGNOSTIC:" in text
    )
    payload = {
        "schema": "step_19_17_v6_diagnostic_result_v1",
        "date": "2026-08-25",
        "protocol_sha256": sha256(PROTOCOL),
        "case": case,
        "command": cmd,
        "return_code": return_code,
        "timed_out": timed_out,
        "elapsed_s": round(time.monotonic() - start, 3),
        "task_result": result_text,
        "task_success_required": False,
        "diagnostic_sufficient": sufficient,
        "trace_row_count": len(trace_rows),
        "trace_all_finite": finite,
        "console_log": console.relative_to(ROOT).as_posix(),
        "console_sha256": sha256(console),
        "trace": trace.relative_to(ROOT).as_posix() if trace.is_file() else None,
        "trace_sha256": sha256(trace) if trace.is_file() else None,
        "control_change": False,
    }
    write(RESULT, payload)
    print(f"STEP_19_17_V6_DIAGNOSTIC: {'SUFFICIENT' if sufficient else 'INSUFFICIENT'} ({len(trace_rows)} trace rows; task={result_text})")
    return 0 if sufficient else 1


if __name__ == "__main__":
    raise SystemExit(main())
