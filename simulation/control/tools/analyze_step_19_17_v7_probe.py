#!/usr/bin/env python3
"""Analyze the Step19.17-v7 candidate probe."""

from __future__ import annotations
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];PROTOCOL=ROOT/"results/step_19_17_v7_probe_protocol.json";MATRIX=ROOT/"results/step_19_17_v7_probe_matrix.json";OUTPUT=ROOT/"results/step_19_17_v7_probe_analysis.json"
def sha256(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    if OUTPUT.exists():raise FileExistsError("Refusing to overwrite v7 analysis")
    protocol=json.loads(PROTOCOL.read_text());m=json.loads(MATRIX.read_text());rows=m["runs"];completed=[r for r in rows if "max_grasp_slip_mm" in r.get("metrics",{})];contacts=[c for r in rows for c in r["contacts"]];texts=[(r,(ROOT/r["console_log"]).read_text(errors="replace")) for r in rows]
    checks={"protocol_hash":m["protocol_sha256"]==sha256(PROTOCOL),"complete_3":len(rows)==3 and m["complete"],"success_3":len(rows)==3 and all(r["result"]=="SUCCESS" for r in rows),"valid_3":len(rows)==3 and all(r["valid_run"] for r in rows),"safe_3":len(rows)==3 and all(r["safe"] for r in rows),"slip_at_most_2mm":len(completed)==3 and all(float(r["metrics"]["max_grasp_slip_mm"])<=2 for r in completed),"contact_gap_valid":len(contacts)==6 and all(abs(c["signed_total_aperture_gap_mm"])<=.20 for c in contacts),"no_latch_timeout":all("release_latch' timed out" not in r["result"] for r in rows),"no_guide_crossing":all("guide boundary" not in r["result"] for r in rows),"controller_3":all("STEP19_17_V7_ENTRY_ANCHOR_CONTROL:" in t for _,t in texts),"transport_3":all("STEP19_17_V7_NEW_TRANSPORT_MARGIN:" in t for _,t in texts),"console_hashes":all(sha256(ROOT/r["console_log"])==r["console_sha256"] for r in rows),"v6_matrix_unchanged":next(x["sha256"] for x in protocol["frozen_inputs"] if x["path"]=="results/step_19_17_v6_probe_matrix.json")==sha256(ROOT/"results/step_19_17_v6_probe_matrix.json")}
    passed=all(checks.values());p={"schema":"step_19_17_v7_probe_analysis_v1","date":"2026-08-25","passed":passed,"classification":"viability_probe_accepted" if passed else "complete_negative_v7_probe","checks":checks,"aggregate":m["aggregate"],"decision":{"full_paired_matrix_allowed":passed,"probe_counts_as_reliability_claim":False,"same_probe_rerun_or_retune_allowed":False}};OUTPUT.write_text(json.dumps(p,ensure_ascii=False,indent=2)+"\n");print(f"STEP_19_17_V7_PROBE_ANALYSIS: {'PASS' if passed else 'COMPLETE_NEGATIVE'} ({sum(checks.values())}/{len(checks)} gates)");return 0 if passed else 1
if __name__=="__main__":raise SystemExit(main())
