#!/usr/bin/env python3
"""Run the frozen Step19.17 physical development matrix."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path: sys.path.insert(0, str(ROOT / "tools"))
import run_step_30_9r2_development_matrix as dev  # noqa: E402

PROTOCOL = ROOT / "results/step_19_17_development_protocol.json"
AUDIT = ROOT / "results/step_19_17_development_protocol_audit.json"
MARKER = ROOT / "results/step_19_17_development_execution_marker.json"
RAW = ROOT / "results/step_19_17_development_raw"
SUMMARY = ROOT / "results/step_19_17_development_matrix.json"
CANDIDATE = ROOT / "steps/step_19_17_old_battery_physical_reliability.py"


def load(p: Path) -> dict: return json.loads(p.read_text())
def write(p: Path, d: dict) -> None:
    t = p.with_suffix(p.suffix + ".tmp"); t.parent.mkdir(parents=True, exist_ok=True); t.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n"); t.replace(p)


def command(case: dict, output: Path, max_steps: int) -> list[str]:
    cmd = dev.command(case, output, max_steps)
    if case["physical_system"] == "step19_17_candidate_r2": cmd[1] = str(CANDIDATE)
    return cmd


def summarize(payload: dict, protocol: dict) -> None:
    runs = payload["runs"]; cand = [r for r in runs if r["physical_system"] == "step19_17_candidate_r2"]
    candidate_ok = len(cand) == 6 and all(r["result"] == "SUCCESS" and r["valid_run"] and r["safe"] for r in cand)
    slip_ok = len(cand) == 6 and all(float(r["metrics"].get("max_grasp_slip_mm", 99)) <= 2.0 for r in cand)
    gaps = [abs(c["signed_total_aperture_gap_mm"]) for r in cand for c in r["contacts"]]
    gap_ok = len(gaps) == 12 and max(gaps) <= 0.20
    payload["aggregate"] = {"planned": 9, "completed": len(runs), "baseline_success": sum(r["result"] == "SUCCESS" for r in runs if r["physical_system"] == "step19_16_current_r2"), "candidate_success": sum(r["result"] == "SUCCESS" for r in cand), "candidate_valid_safe": sum(r["valid_run"] and r["safe"] for r in cand), "candidate_max_slip_mm": max([float(r["metrics"].get("max_grasp_slip_mm", 99)) for r in cand], default=None), "candidate_max_abs_contact_gap_mm": max(gaps, default=None), "candidate_unsafe": sum(not r["safe"] for r in cand)}
    payload["complete"] = len(runs) == 9
    payload["accepted"] = payload["complete"] and candidate_ok and slip_ok and gap_ok
    payload["status"] = "accepted" if payload["accepted"] else "complete_negative" if payload["complete"] else "partial"


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument("--resume",action="store_true"); ap.add_argument("--prepare-only",action="store_true"); args=ap.parse_args()
    p=load(PROTOCOL); a=load(AUDIT)
    if not a["passed"] or a["protocol_sha256"] != dev.sha256(PROTOCOL): raise RuntimeError("stale Step19.17 audit")
    for row in p["frozen_inputs"] + p["frozen_sources"]:
        path=ROOT/row["path"]
        if not path.is_file() or dev.sha256(path)!=row["sha256"] or path.stat().st_size!=row["bytes"]: raise RuntimeError(f"frozen input changed: {row['path']}")
    if args.prepare_only:
        for case in p["cases"]: print(" ".join(command(case, RAW/case["case_id"], p["execution"]["max_steps"])))
        print("STEP_19_17_PREPARE: PASS (9 commands)"); return 0
    if not MARKER.exists():
        if RAW.exists() or SUMMARY.exists(): raise FileExistsError("output without marker")
        write(MARKER,{"schema":"step_19_17_development_execution_marker_v1","opened_at_utc":datetime.now(timezone.utc).isoformat(),"protocol_sha256":dev.sha256(PROTOCOL),"completed_case_rerun_forbidden":True})
    elif not args.resume: raise FileExistsError("already opened; resume absent only")
    payload={"schema":"step_19_17_development_matrix_v1","date":"2026-08-25","protocol_sha256":dev.sha256(PROTOCOL),"runs":[],"status":"partial"}
    if SUMMARY.exists(): payload=load(SUMMARY)
    done={r["case_id"] for r in payload["runs"]}
    for i,case in enumerate(p["cases"],1):
        if case["case_id"] in done: continue
        out=RAW/case["case_id"]; out.mkdir(parents=True,exist_ok=False); cmd=command(case,out,p["execution"]["max_steps"]); log=out/"console.log"; start=time.monotonic()
        with log.open("x") as f: rc,to,text=dev.base.stream_process(cmd,f,p["execution"]["timeout_s"])
        matches=re.findall(r"^RESULT:\s+(.+)$",text,re.M); result=matches[-1] if matches else "MISSING"; evidence=dev.evaluate(case,rc,to,result,text,out)
        if case["physical_system"] == "step19_16_current_r2": evidence["valid_run"] = evidence["runner_completed"] if "runner_completed" in evidence else evidence["gates"].get("runner_completed",False)
        payload["runs"].append({**case,"command":cmd,"return_code":rc,"timed_out":to,"elapsed_s":round(time.monotonic()-start,3),"result":result,"console_log":log.relative_to(ROOT).as_posix(),"console_sha256":dev.sha256(log),**evidence}); summarize(payload,p); write(SUMMARY,payload)
        print(f"[{i}/9] {case['case_id']}: {result}; valid={evidence['valid_run']}; safe={evidence['safe']}",flush=True)
    summarize(payload,p); write(SUMMARY,payload); print(f"STEP_19_17_DEVELOPMENT: {payload['status'].upper()} (9/9)"); return 0 if payload["accepted"] else 1


if __name__ == "__main__": raise SystemExit(main())
