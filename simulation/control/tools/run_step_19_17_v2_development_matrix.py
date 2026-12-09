#!/usr/bin/env python3
"""Run the frozen Step19.17-v2 physical development matrix."""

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


PROTOCOL = ROOT / "results/step_19_17_v2_development_protocol.json"
AUDIT = ROOT / "results/step_19_17_v2_development_protocol_audit.json"
MARKER = ROOT / "results/step_19_17_v2_development_execution_marker.json"
RAW = ROOT / "results/step_19_17_v2_development_raw"
SUMMARY = ROOT / "results/step_19_17_v2_development_matrix.json"
CANDIDATE = ROOT / "steps/step_19_17_v2_reachable_clearance_reliability.py"


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def write(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def command(case: dict, output: Path, max_steps: int) -> list[str]:
    cmd = development.command(case, output, max_steps)
    if case["physical_system"] == "step19_17_v2_candidate_r2":
        cmd[1] = str(CANDIDATE)
    return cmd


def summarize(payload: dict) -> None:
    runs = payload["runs"]
    candidate = [r for r in runs if r["physical_system"] == "step19_17_v2_candidate_r2"]
    completed_candidate = [r for r in candidate if "max_grasp_slip_mm" in r.get("metrics", {})]
    contacts = [contact for row in candidate for contact in row["contacts"]]
    candidate_complete = len(candidate) == 6
    candidate_success = candidate_complete and all(r["result"] == "SUCCESS" and r["valid_run"] and r["safe"] for r in candidate)
    slip_ok = candidate_complete and len(completed_candidate) == 6 and all(float(r["metrics"]["max_grasp_slip_mm"]) <= 2.0 for r in completed_candidate)
    gap_ok = len(contacts) == 12 and all(abs(c["signed_total_aperture_gap_mm"]) <= 0.20 for c in contacts)
    no_latch_timeout = all("release_latch' timed out" not in r["result"] for r in candidate)
    no_guide_crossing = all("guide boundary" not in r["result"] for r in candidate)
    payload["aggregate"] = {
        "planned": 9, "completed": len(runs),
        "baseline_success": sum(r["result"] == "SUCCESS" for r in runs if r["physical_system"] == "step19_16_current_r2"),
        "candidate_success": sum(r["result"] == "SUCCESS" for r in candidate),
        "candidate_valid_safe": sum(r["valid_run"] and r["safe"] for r in candidate),
        "candidate_max_slip_mm": max([float(r["metrics"]["max_grasp_slip_mm"]) for r in completed_candidate], default=None),
        "candidate_max_abs_contact_gap_mm": max([abs(c["signed_total_aperture_gap_mm"]) for c in contacts], default=None),
        "candidate_unsafe": sum(not r["safe"] for r in candidate),
        "candidate_release_latch_timeout": sum("release_latch' timed out" in r["result"] for r in candidate),
        "candidate_guide_crossing": sum("guide boundary" in r["result"] for r in candidate),
    }
    payload["complete"] = len(runs) == 9
    payload["accepted"] = payload["complete"] and candidate_success and slip_ok and gap_ok and no_latch_timeout and no_guide_crossing
    payload["status"] = "accepted" if payload["accepted"] else "complete_negative" if payload["complete"] else "partial"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    protocol = load(PROTOCOL)
    audit = load(AUDIT)
    if not audit["passed"] or audit["protocol_sha256"] != development.sha256(PROTOCOL):
        raise RuntimeError("stale Step19.17-v2 audit")
    for row in protocol["frozen_inputs"] + protocol["frozen_sources"]:
        path = ROOT / row["path"]
        if not path.is_file() or development.sha256(path) != row["sha256"] or path.stat().st_size != row["bytes"]:
            raise RuntimeError(f"frozen input changed: {row['path']}")
    if args.prepare_only:
        for case in protocol["cases"]:
            print(" ".join(command(case, RAW / case["case_id"], protocol["execution"]["max_steps"])))
        print("STEP_19_17_V2_PREPARE: PASS (9 commands)")
        return 0
    if not MARKER.exists():
        if RAW.exists() or SUMMARY.exists():
            raise FileExistsError("output without marker")
        write(MARKER, {
            "schema": "step_19_17_v2_development_execution_marker_v1",
            "opened_at_utc": datetime.now(timezone.utc).isoformat(),
            "protocol_sha256": development.sha256(PROTOCOL),
            "completed_case_rerun_forbidden": True,
        })
    elif not args.resume:
        raise FileExistsError("already opened; resume absent cases only")
    payload = {
        "schema": "step_19_17_v2_development_matrix_v1", "date": "2026-08-25",
        "protocol_sha256": development.sha256(PROTOCOL), "runs": [], "status": "partial",
    }
    if SUMMARY.exists():
        payload = load(SUMMARY)
    done = {r["case_id"] for r in payload["runs"]}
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
        evidence = development.evaluate(case, return_code, timed_out, (re.findall(r"^RESULT:\s+(.+)$", text, re.M) or ["MISSING"])[-1], text, output)
        result = (re.findall(r"^RESULT:\s+(.+)$", text, re.M) or ["MISSING"])[-1]
        if case["physical_system"] == "step19_16_current_r2":
            evidence["valid_run"] = evidence.get("runner_completed", evidence["gates"].get("runner_completed", False))
        payload["runs"].append({
            **case, "command": cmd, "return_code": return_code, "timed_out": timed_out,
            "elapsed_s": round(time.monotonic() - start, 3), "result": result,
            "console_log": console.relative_to(ROOT).as_posix(), "console_sha256": development.sha256(console),
            **evidence,
        })
        summarize(payload)
        write(SUMMARY, payload)
        print(f"[{index}/9] {case['case_id']}: {result}; valid={evidence['valid_run']}; safe={evidence['safe']}", flush=True)
    summarize(payload)
    write(SUMMARY, payload)
    print(f"STEP_19_17_V2_DEVELOPMENT: {payload['status'].upper()} (9/9)")
    return 0 if payload["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
