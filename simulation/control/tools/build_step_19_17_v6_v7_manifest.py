#!/usr/bin/env python3
"""Build the Step19.17-v6/v7 negative-result manifest."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUTPUT=ROOT/"results/step_19_17_v6_v7_result_manifest.json"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    if OUTPUT.exists():raise FileExistsError("Refusing to overwrite v6/v7 manifest")
    files=["results/step_19_17_v6_contact_semantics_audit.json","results/step_19_17_v6_diagnostic_definition.md","results/step_19_17_v6_diagnostic_protocol.json","results/step_19_17_v6_diagnostic_protocol_audit.json","results/step_19_17_v6_diagnostic_execution_marker.json","results/step_19_17_v6_diagnostic_result.json","results/step_19_17_v6_diagnostic_analysis.json","results/step_19_17_v6_ik_tolerance_cause.json","results/step_19_17_v6_bounded_force_bias_audit.json","results/step_19_17_v6_probe_definition.md","results/step_19_17_v6_probe_protocol.json","results/step_19_17_v6_probe_protocol_audit.json","results/step_19_17_v6_probe_execution_marker.json","results/step_19_17_v6_probe_matrix.json","results/step_19_17_v6_probe_analysis.json","results/step_19_17_v6_probe_livelock_diagnosis.json","results/step_19_17_v6_probe_livelock_diagnosis_v2.json","results/step_19_17_v7_entry_anchor_audit.json","results/step_19_17_v7_probe_definition.md","results/step_19_17_v7_probe_protocol.json","results/step_19_17_v7_probe_protocol_audit.json","results/step_19_17_v7_probe_execution_marker.json","results/step_19_17_v7_probe_matrix.json","results/step_19_17_v7_probe_analysis.json","results/step_19_17_v6_v7_summary.md","steps/step_19_17_v6_command_force_diagnostic.py","steps/step_19_17_v6_bounded_force_bias_reliability.py","steps/step_19_17_v7_entry_anchor_slow_axial_reliability.py","tools/step_19_17_v6_bounded_force_bias_control.py","tools/step_19_17_v7_entry_anchor_control.py","README.md","PROJECT_STATUS.md","PAPER_LOGIC.md","RESEARCH_ROADMAP.md","steps/README.md","STEP_30_LOG.md","results/step_19_17_v5_development_matrix.json","results/step_30_9r2_confirmation_matrix.json"]
    rows=[]
    for rel in files:
        p=ROOT/rel
        if not p.is_file():raise FileNotFoundError(rel)
        rows.append({"path":rel,"sha256":sha(p),"bytes":p.stat().st_size})
    payload={"schema":"step_19_17_v6_v7_result_manifest_v1","date":"2026-08-25","status":"complete_negative_not_adopted","aggregate":{"causal_trace_rows":1869,"contact_semantics_audit":"13/13","ik_tolerance_cause":"10/10","v6_control_audit":"31/31","v6_probe":"0/3_safe_timeouts","v6_livelock_diagnosis_v1":"8/9_retained","v6_livelock_diagnosis_v2":"10/10","v7_control_audit":"26/26","v7_probe":"0/3","v7_probe_analysis":"7/13"},"decision":{"v6_adopted":False,"v7_adopted":False,"full_matrix_opened":False,"gui_started":False,"video_created":False,"next_requires_grasp_bias_causal_pair":True},"files":rows};OUTPUT.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n");print(f"STEP_19_17_V6_V7_MANIFEST: WRITTEN ({len(rows)} files)");return 0
if __name__=="__main__":raise SystemExit(main())
