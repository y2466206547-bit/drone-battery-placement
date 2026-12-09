#!/usr/bin/env python3
"""Freeze the Step19.17-v7 candidate probe."""

from __future__ import annotations
import hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; OUTPUT = ROOT / "results/step_19_17_v7_probe_protocol.json"
def sha256(p: Path) -> str: return hashlib.sha256(p.read_bytes()).hexdigest()
def record(r: str) -> dict:
    p = ROOT / r; return {"path": r, "sha256": sha256(p), "bytes": p.stat().st_size}
def arguments(v: list[float]) -> list:
    by,bz,px,py,yaw,mass,friction,delay=v; return ["--bay-body-translation-error-mm",0.0,by,bz,"--new-battery-xy-mm",px,py,"--new-battery-yaw-deg",yaw,"--battery-mass",mass,"--friction-scale",friction,"--wrist-observation-delay-ms",delay]

def main() -> int:
    if OUTPUT.exists(): raise FileExistsError("Refusing to overwrite v7 probe protocol")
    conditions=[("negative_y_entry_anchor",192220,[-0.70,0.15,0.71,-0.49,0.16,0.414,1.00,54.0]),("positive_y_entry_anchor",192221,[0.56,0.07,0.75,-0.50,-0.08,0.418,0.95,39.0]),("heavy_low_friction_entry_anchor",192222,[0.65,-0.13,-0.66,0.67,-0.24,0.422,0.78,98.0])]
    cases=[{"case_id":f"step19_17_v7_probe_{c}_candidate_analytic","condition_id":c,"condition_class":"candidate_viability_probe_not_full_matrix","physical_system":"step19_17_v7_candidate_r2","visual_method":"parent_preserving_r2","arm":"analytic","seed":s,"fault":"none","arguments":arguments(v)} for c,s,v in conditions]
    inputs=["pick_place_ik.py","steps/step_19_16_visible_physical_friction_grasp.py","steps/step_19_17_v7_entry_anchor_slow_axial_reliability.py","tools/step_19_17_v7_entry_anchor_control.py","tools/step_30_9r2_parent_preserving_fallback.py","results/step_19_17_v6_probe_livelock_diagnosis_v2.json","results/step_19_17_v7_entry_anchor_audit.json","results/step_19_17_v7_probe_definition.md","results/step_19_17_v6_probe_matrix.json","results/step_19_17_v5_development_matrix.json","results/step_30_9r2_confirmation_matrix.json","results/step_30_7_corrective_actor_candidates_v1/epochs_20.pt","results/step_28_8_quality_residual_model.json"]
    sources=["tools/build_step_19_17_v7_probe_protocol.py","tools/audit_step_19_17_v7_probe_protocol.py","tools/run_step_19_17_v7_probe.py","tools/analyze_step_19_17_v7_probe.py"]
    payload={"schema":"step_19_17_v7_probe_protocol_v1","date":"2026-08-25","status":"frozen_before_candidate_only_viability_probe","scope":"three fresh analytic v7 candidate probes; not paired matrix","candidate":{"entry_measured_battery_y_anchor":True,"extract_ik_position_tolerance_mm":0.01,"maximum_absolute_bias_mm":0.30,"active_axial_step_mm":0.08,"hard_safety_threshold_change":False,"true_bay_or_clearance_control":False,"attachment":False},"condition_generation":{"namespace":"192220-192222","prior_seed_overlap_count":0,"selected_before_execution":True,"conditions":[{"condition_id":c,"seed":s,"values":v} for c,s,v in conditions]},"cases":cases,"planned_run_count":3,"acceptance":{"candidate_success_valid_safe":"3_of_3","candidate_unsafe":0,"maximum_grasp_slip_mm":2.0,"maximum_absolute_contact_gap_mm":0.20,"guide_crossing":0,"release_latch_timeout":0,"controller_present":"3_of_3","new_transport_margin_executed":"3_of_3"},"frozen_inputs":[record(x) for x in inputs],"frozen_sources":[record(x) for x in sources],"execution":{"headless":True,"max_steps":40000,"timeout_s":360,"completed_case_rerun_forbidden":True,"resume_only_absent":True},"outputs":{"marker":"results/step_19_17_v7_probe_execution_marker.json","raw":"results/step_19_17_v7_probe_raw","matrix":"results/step_19_17_v7_probe_matrix.json","analysis":"results/step_19_17_v7_probe_analysis.json"},"next_stop":"paired matrix allowed only if all gates pass"}
    OUTPUT.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n"); print("STEP_19_17_V7_PROBE_PROTOCOL: FROZEN (3 candidate probes)"); return 0
if __name__ == "__main__": raise SystemExit(main())
