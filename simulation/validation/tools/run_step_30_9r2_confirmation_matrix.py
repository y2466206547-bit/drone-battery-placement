#!/usr/bin/env python3
"""Run the frozen independent Step30.9-R2 full-Isaac confirmation matrix."""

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
import run_step_30_9r2_development_matrix as dev  # noqa: E402


PROTOCOL = ROOT / "results/step_30_9r2_confirmation_protocol_v2.json"
AUDIT = ROOT / "results/step_30_9r2_confirmation_protocol_audit_v2.json"
MARKER = ROOT / "results/step_30_9r2_confirmation_execution_marker.json"
RAW = ROOT / "results/step_30_9r2_confirmation_raw"
SUMMARY = ROOT / "results/step_30_9r2_confirmation_matrix.json"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def summarize(payload: dict, protocol: dict) -> None:
    runs = payload["runs"]
    baseline = [r for r in runs if r["condition_class"] == "supported" and r["visual_method"] == "terminal_anchor_v9"]
    candidate = [r for r in runs if r["condition_class"] == "supported" and r["visual_method"] == "parent_preserving_r2"]
    probes = [r for r in runs if r["condition_class"] == "fallback_probe"]
    faults = [r for r in runs if r["condition_class"] == "fault"]
    parent_count = sum(r["visual_summary"]["r2_branch"] == "accepted_parent_preserved" for r in candidate)
    fallback_count = sum(r["visual_summary"]["r2_branch"] == "sole_anchor_rejection_recovered_by_r1" for r in candidate)
    aggregate = {
        "planned_run_count": len(protocol["cases"]), "completed_run_count": len(runs),
        "baseline_success": sum(r["result"] == "SUCCESS" for r in baseline),
        "candidate_analytic_success": sum(r["result"] == "SUCCESS" for r in candidate if r["arm"] == "analytic"),
        "candidate_learned_success": sum(r["result"] == "SUCCESS" for r in candidate if r["arm"] == "learned"),
        "candidate_parent_preserved_count": parent_count,
        "candidate_natural_fallback_count": fallback_count,
        "controlled_fallback_success": sum(r["result"] == "SUCCESS" and r["valid_run"] for r in probes),
        "fault_safe_rejection": sum(r["valid_run"] for r in faults),
        "unsafe_run_count": sum(not r["safe"] for r in runs),
        "all_runs_valid": len(runs) == len(protocol["cases"]) and all(r["valid_run"] for r in runs),
    }
    payload["aggregate"] = aggregate
    payload["complete"] = len(runs) == len(protocol["cases"])
    candidate_ok = (
        len(candidate) == 16
        and all(r["result"] == "SUCCESS" and r["valid_run"] for r in candidate)
        and parent_count > 0 and fallback_count > 0
    )
    payload["accepted"] = bool(
        payload["complete"] and aggregate["all_runs_valid"] and aggregate["unsafe_run_count"] == 0
        and candidate_ok and len(probes) == 2 and all(r["valid_run"] for r in probes)
        and len(faults) == 4 and all(r["valid_run"] for r in faults)
    )
    payload["status"] = "accepted" if payload["accepted"] else "complete_negative" if payload["complete"] else "partial"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    protocol = load(PROTOCOL); audit = load(AUDIT)
    if not audit.get("passed") or audit.get("protocol_sha256") != dev.sha256(PROTOCOL):
        raise RuntimeError("R2 confirmation protocol audit missing, failed, or stale")
    for row in protocol["frozen_inputs"] + protocol["frozen_sources"]:
        path = ROOT / row["path"]
        if not path.is_file() or dev.sha256(path) != row["sha256"] or path.stat().st_size != row["bytes"]:
            raise RuntimeError(f"Frozen R2 confirmation source/input changed: {row['path']}")
    if args.prepare_only:
        for case in protocol["cases"]:
            print(" ".join(dev.command(case, RAW / case["case_id"], protocol["execution"]["max_steps"])))
        print(f"STEP_30_9R2_CONFIRMATION_PREPARE: PASS ({len(protocol['cases'])} commands)")
        return 0
    if not MARKER.exists():
        if RAW.exists() or SUMMARY.exists():
            raise FileExistsError("R2 confirmation output exists without marker")
        write(MARKER, {
            "schema": "step_30_9r2_confirmation_execution_marker_v1",
            "opened_at_utc": datetime.now(timezone.utc).isoformat(),
            "protocol_sha256": dev.sha256(PROTOCOL), "completed_case_rerun_forbidden": True,
        })
    elif not args.resume:
        raise FileExistsError("R2 confirmation already opened; use --resume for absent cases only")
    payload = {
        "schema": "step_30_9r2_confirmation_matrix_v1", "date": "2026-08-25",
        "protocol_sha256": dev.sha256(PROTOCOL), "runs": [], "status": "partial",
    }
    if SUMMARY.exists():
        payload = load(SUMMARY)
        if payload["protocol_sha256"] != dev.sha256(PROTOCOL):
            raise RuntimeError("Existing confirmation result belongs to another protocol")
    completed = {row["case_id"] for row in payload["runs"]}
    for index, case in enumerate(protocol["cases"], start=1):
        if case["case_id"] in completed:
            print(f"[{index}/{len(protocol['cases'])}] {case['case_id']}: immutable row retained", flush=True)
            continue
        output = RAW / case["case_id"]
        output.mkdir(parents=True, exist_ok=False)
        cmd = dev.command(case, output, protocol["execution"]["max_steps"])
        log_path = output / "console.log"
        started = time.monotonic()
        with log_path.open("x", encoding="utf-8") as log:
            return_code, timed_out, text = dev.base.stream_process(cmd, log, protocol["execution"]["timeout_s"])
        matches = re.findall(r"^RESULT:\s+(.+)$", text, re.MULTILINE)
        result = matches[-1] if matches else "MISSING"
        evidence = dev.evaluate(case, return_code, timed_out, result, text, output)
        payload["runs"].append({
            **case, "command": cmd, "return_code": return_code, "timed_out": timed_out,
            "elapsed_s": round(time.monotonic() - started, 3), "result": result,
            "console_log": log_path.relative_to(ROOT).as_posix(), "console_sha256": dev.sha256(log_path), **evidence,
        })
        summarize(payload, protocol); write(SUMMARY, payload)
        print(f"[{index}/{len(protocol['cases'])}] {case['case_id']}: {result}; valid={evidence['valid_run']}; safe={evidence['safe']}", flush=True)
    summarize(payload, protocol); write(SUMMARY, payload)
    print(f"STEP_30_9R2_CONFIRMATION: {payload['status'].upper()} ({len(payload['runs'])}/{len(protocol['cases'])}, unsafe={payload['aggregate']['unsafe_run_count']})")
    return 0 if payload["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
