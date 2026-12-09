#!/usr/bin/env python3
"""Freeze the v7 deployment-state corrective-imitation study."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUTPUT=ROOT/"results/step_30_7_corrective_training_protocol_v1.json"
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def item(path): p=ROOT/path; return {"path":path,"sha256":sha(p)}
def main():
 if OUTPUT.exists(): raise FileExistsError("Refusing overwrite")
 base=json.loads((ROOT/"results/step_30_6_rehearsal_training_protocol.json").read_text()); failure=json.loads((ROOT/"results/step_30_7_development_v7.json").read_text())
 if failure["runs"][1]["policy_summary"]["learned_authority_fraction"]<.8 or failure["runs"][1]["result"]=="SUCCESS": raise RuntimeError("corrective training boundary invalid")
 payload={"schema":"step_30_7_corrective_training_protocol_v1","date":"2026-08-23","status":"frozen_before_training","purpose":"deployment_state_corrective_imitation_with_original_lfd_rehearsal","seed":307700,
 "source_model":item("results/step_30_6_lfd_rehearsal_sac/seed_305000.pt"),"deployment_runtime":item("results/step_30_7_development_raw_v7/step30_7_v7_nominal_learned/step_30_7_policy_runtime.json"),"v7_failure":item("results/step_30_7_development_v7.json"),"demonstrations":item("results/step_30_2_expert_demonstrations/train.npz"),"calibration":base["calibration"],"trainer":item("tools/train_step_30_7_deployment_corrective_actor.py"),
 "development_conditions":base["development_conditions"],"development_faults":base["development_faults"],"observation_z_threshold":12.0,"training":{"candidate_epochs":[5,20,80],"learning_rate":0.0003,"batch_size":256,"deployment_loss_weight":4.0,"rare_demo_weight":8.0,"gradient_clip":10.0,"trainable":"actor_mean_head_only"},"selection":{"minimum_development_success":30,"minimum_development_authority":0.80,"minimum_precontact_median_speed_scale":0.75,"then":"minimum_development_median_success_decisions_then_corrective_mse_then_epochs"},"step30_6_shared_sealed_accessed_for_training_selection":False,"next_stop":"select_one_candidate_then_one_nominal_v8_full_isaac_pair"}
 OUTPUT.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n"); print("STEP_30_7_CORRECTIVE_TRAINING_PROTOCOL: FROZEN (3 candidates; sealed closed)"); return 0
if __name__=="__main__": raise SystemExit(main())
