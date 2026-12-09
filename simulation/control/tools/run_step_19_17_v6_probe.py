#!/usr/bin/env python3
"""Run the frozen Step19.17-v6 candidate viability probe."""

from __future__ import annotations

import argparse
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


PROTOCOL = ROOT / "results/step_19_17_v6_probe_protocol.json"
AUDIT = ROOT / "results/step_19_17_v6_probe_protocol_audit.json"
MARKER = ROOT / "results/step_19_17_v6_probe_execution_marker.json"
RAW = ROOT / "results/step_19_17_v6_probe_raw"
SUMMARY = ROOT / "results/step_19_17_v6_probe_matrix.json"
CANDIDATE = ROOT / "steps/step_19_17_v6_bounded_force_bias_reliability.py"


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def write(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def command(case: dict, output: Path, max_steps: int) -> list[str]:
    cmd = development.command(case, output, max_steps)
    cmd[1] = str(CANDIDATE)
    return cmd


def summarize(payload: dict) -> None:
    rows = payload["runs"]
    completed = [row for row in rows if "max_grasp_slip_mm" in row.get("metrics", {})]
    contacts = [contact for row in rows for contact in row["contacts"]]
    texts = [(row, (ROOT / row["console_log"]).read_text(errors="replace")) for row in rows]
    controller = [row for row, text in texts if "STEP19_17_V6_BOUNDED_FORCE_BIAS:" in text]
    transport = [row for row, text in texts if "STEP19_17_V6_NEW_TRANSPORT_MARGIN:" in text]
    success = len(rows) == 3 and all(row["result"] == "SUCCESS" and row["valid_run"] and row["safe"] for row in rows)
    slip = len(completed) == 3 and all(float(row["metrics"]["max_grasp_slip_mm"]) <= 2.0 for row in completed)
    gap = len(contacts) == 6 and all(abs(contact["signed_total_aperture_gap_mm"]) <= 0.20 for contact in contacts)
    no_latch = all("release_latch' timed out" not in row["result"] for row in rows)
    no_cross = all("guide boundary" not in row["result"] for row in rows)
    payload["aggregate"] = {
        "planned": 3,
        "completed": len(rows),
        "success": sum(row["result"] == "SUCCESS" for row in rows),
        "valid_safe": sum(row["valid_run"] and row["safe"] for row in rows),
        "unsafe": sum(not row["safe"] for row in rows),
        "maximum_grasp_slip_mm": max([float(row["metrics"]["max_grasp_slip_mm"]) for row in completed], default=None),
        "maximum_absolute_contact_gap_mm": max([abs(contact["signed_total_aperture_gap_mm"]) for contact in contacts], default=None),
        "controller_present": len(controller),
        "new_transport_margin_executed": len(transport),
        "release_latch_timeout": sum("release_latch' timed out" in row["result"] for row in rows),
        "guide_crossing": sum("guide boundary" in row["result"] for row in rows),
    }
    payload["complete"] = len(rows) == 3
    payload["accepted"] = payload["complete"] and success and slip and gap and no_latch and no_cross and len(controller) == 3 and len(transport) == 3
    payload["status"] = "accepted" if payload["accepted"] else "complete_negative" if payload["complete"] else "partial"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    protocol = load(PROTOCOL)
    audit = load(AUDIT)
    if not audit["passed"] or audit["protocol_sha256"] != development.sha256(PROTOCOL):
        raise RuntimeError("stale Step19.17-v6 probe audit")
    for row in protocol["frozen_inputs"] + protocol["frozen_sources"]:
        path = ROOT / row["path"]
        if not path.is_file() or development.sha256(path) != row["sha256"] or path.stat().st_size != row["bytes"]:
            raise RuntimeError(f"frozen input changed: {row['path']}")
    if args.prepare_only:
        for case in protocol["cases"]:
            print(" ".join(command(case, RAW / case["case_id"], protocol["execution"]["max_steps"])))
        print("STEP_19_17_V6_PROBE_PREPARE: PASS (3 commands)")
        return 0
    if not MARKER.exists():
        if RAW.exists() or SUMMARY.exists():
            raise FileExistsError("probe output without marker")
        write(MARKER, {
            "schema": "step_19_17_v6_probe_execution_marker_v1",
            "opened_at_utc": datetime.now(timezone.utc).isoformat(),
            "protocol_sha256": development.sha256(PROTOCOL),
            "completed_case_rerun_forbidden": True,
        })
    elif not args.resume:
        raise FileExistsError("probe already opened; resume absent only")
    payload = {
        "schema": "step_19_17_v6_probe_matrix_v1",
        "date": "2026-08-25",
        "protocol_sha256": development.sha256(PROTOCOL),
        "runs": [],
        "status": "partial",
    }
    if SUMMARY.exists():
        payload = load(SUMMARY)
    done = {row["case_id"] for row in payload["runs"]}
    for index, case in enumerate(protocol["cases"], 1):
        if case["case_id"] in done:
            continue
        output = RAW / case["case_id"]
        output.mkdir(parents=True, exist_ok=False)
        cmd = command(case, output, protocol["execution"]["max_steps"])
        console = output / "console.log"
        start = time.monotonic()
        with console.open("x") as stream:
            return_code, timed_out, text = development.base.stream_process(cmd, stream, protocol["execution"]["timeout_s"])
        result = (re.findall(r"^RESULT:\s+(.+)$", text, re.M) or ["MISSING"])[-1]
        evidence = development.evaluate(case, return_code, timed_out, result, text, output)
        payload["runs"].append({
            **case,
            "command": cmd,
            "return_code": return_code,
            "timed_out": timed_out,
            "elapsed_s": round(time.monotonic() - start, 3),
            "result": result,
            "console_log": console.relative_to(ROOT).as_posix(),
            "console_sha256": development.sha256(console),
            **evidence,
        })
        summarize(payload)
        write(SUMMARY, payload)
        print(f"[{index}/3] {case['case_id']}: {result}; valid={evidence['valid_run']}; safe={evidence['safe']}", flush=True)
    summarize(payload)
    write(SUMMARY, payload)
    print(f"STEP_19_17_V6_PROBE: {payload['status'].upper()} (3/3)")
    return 0 if payload["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
