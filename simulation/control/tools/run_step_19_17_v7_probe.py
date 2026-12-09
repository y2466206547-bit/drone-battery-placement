#!/usr/bin/env python3
"""Run the frozen Step19.17-v7 probe."""

from __future__ import annotations
import argparse, json, re, sys, time
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT/"tools") not in sys.path:sys.path.insert(0,str(ROOT/"tools"))
import run_step_30_9r2_development_matrix as development  # noqa:E402

PROTOCOL=ROOT/"results/step_19_17_v7_probe_protocol.json"; AUDIT=ROOT/"results/step_19_17_v7_probe_protocol_audit.json"; MARKER=ROOT/"results/step_19_17_v7_probe_execution_marker.json"; RAW=ROOT/"results/step_19_17_v7_probe_raw"; SUMMARY=ROOT/"results/step_19_17_v7_probe_matrix.json"; CANDIDATE=ROOT/"steps/step_19_17_v7_entry_anchor_slow_axial_reliability.py"
def load(p):return json.loads(p.read_text())
def write(p,x):
    t=p.with_suffix(p.suffix+".tmp");p.parent.mkdir(parents=True,exist_ok=True);t.write_text(json.dumps(x,ensure_ascii=False,indent=2)+"\n");t.replace(p)
def command(case,out,max_steps):
    cmd=development.command(case,out,max_steps);cmd[1]=str(CANDIDATE);return cmd
def summarize(p):
    rows=p["runs"]; completed=[r for r in rows if "max_grasp_slip_mm" in r.get("metrics",{})]; contacts=[c for r in rows for c in r["contacts"]]; texts=[(r,(ROOT/r["console_log"]).read_text(errors="replace")) for r in rows]; controller=sum("STEP19_17_V7_ENTRY_ANCHOR_CONTROL:" in t for _,t in texts); transport=sum("STEP19_17_V7_NEW_TRANSPORT_MARGIN:" in t for _,t in texts)
    ok=len(rows)==3 and all(r["result"]=="SUCCESS" and r["valid_run"] and r["safe"] for r in rows); slip=len(completed)==3 and all(float(r["metrics"]["max_grasp_slip_mm"])<=2 for r in completed); gap=len(contacts)==6 and all(abs(c["signed_total_aperture_gap_mm"])<=.20 for c in contacts); nolatch=all("release_latch' timed out" not in r["result"] for r in rows); nocross=all("guide boundary" not in r["result"] for r in rows)
    p["aggregate"]={"planned":3,"completed":len(rows),"success":sum(r["result"]=="SUCCESS" for r in rows),"valid_safe":sum(r["valid_run"] and r["safe"] for r in rows),"unsafe":sum(not r["safe"] for r in rows),"maximum_grasp_slip_mm":max([float(r["metrics"]["max_grasp_slip_mm"]) for r in completed],default=None),"maximum_absolute_contact_gap_mm":max([abs(c["signed_total_aperture_gap_mm"]) for c in contacts],default=None),"controller_present":controller,"new_transport_margin_executed":transport,"release_latch_timeout":sum("release_latch' timed out" in r["result"] for r in rows),"guide_crossing":sum("guide boundary" in r["result"] for r in rows)};p["complete"]=len(rows)==3;p["accepted"]=p["complete"] and ok and slip and gap and nolatch and nocross and controller==3 and transport==3;p["status"]="accepted" if p["accepted"] else "complete_negative" if p["complete"] else "partial"
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--resume",action="store_true");ap.add_argument("--prepare-only",action="store_true");a=ap.parse_args();protocol=load(PROTOCOL);audit=load(AUDIT)
    if not audit["passed"] or audit["protocol_sha256"]!=development.sha256(PROTOCOL):raise RuntimeError("stale v7 audit")
    for row in protocol["frozen_inputs"]+protocol["frozen_sources"]:
        p=ROOT/row["path"]
        if not p.is_file() or development.sha256(p)!=row["sha256"] or p.stat().st_size!=row["bytes"]:raise RuntimeError(f"frozen input changed: {row['path']}")
    if a.prepare_only:
        for c in protocol["cases"]:print(" ".join(command(c,RAW/c["case_id"],protocol["execution"]["max_steps"])))
        print("STEP_19_17_V7_PROBE_PREPARE: PASS (3 commands)");return 0
    if not MARKER.exists():
        if RAW.exists() or SUMMARY.exists():raise FileExistsError("output without marker")
        write(MARKER,{"schema":"step_19_17_v7_probe_execution_marker_v1","opened_at_utc":datetime.now(timezone.utc).isoformat(),"protocol_sha256":development.sha256(PROTOCOL),"completed_case_rerun_forbidden":True})
    elif not a.resume:raise FileExistsError("opened; resume absent only")
    payload={"schema":"step_19_17_v7_probe_matrix_v1","date":"2026-08-25","protocol_sha256":development.sha256(PROTOCOL),"runs":[],"status":"partial"}
    if SUMMARY.exists():payload=load(SUMMARY)
    done={r["case_id"] for r in payload["runs"]}
    for i,case in enumerate(protocol["cases"],1):
        if case["case_id"] in done:continue
        out=RAW/case["case_id"];out.mkdir(parents=True,exist_ok=False);cmd=command(case,out,protocol["execution"]["max_steps"]);console=out/"console.log";start=time.monotonic()
        with console.open("x") as stream:rc,to,text=development.base.stream_process(cmd,stream,protocol["execution"]["timeout_s"])
        result=(re.findall(r"^RESULT:\s+(.+)$",text,re.M) or ["MISSING"])[-1];e=development.evaluate(case,rc,to,result,text,out);payload["runs"].append({**case,"command":cmd,"return_code":rc,"timed_out":to,"elapsed_s":round(time.monotonic()-start,3),"result":result,"console_log":console.relative_to(ROOT).as_posix(),"console_sha256":development.sha256(console),**e});summarize(payload);write(SUMMARY,payload);print(f"[{i}/3] {case['case_id']}: {result}; valid={e['valid_run']}; safe={e['safe']}",flush=True)
    summarize(payload);write(SUMMARY,payload);print(f"STEP_19_17_V7_PROBE: {payload['status'].upper()} (3/3)");return 0 if payload["accepted"] else 1
if __name__=="__main__":raise SystemExit(main())
