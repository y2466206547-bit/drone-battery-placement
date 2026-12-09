#!/usr/bin/env python3
"""Correct the frozen SAC actor on v7 full-Isaac deployment states."""
from __future__ import annotations
import hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from steps.step_30_2_local_insertion_env import ACTION_HIGH,ACTION_LOW,analytic_expert_action
from steps.step_30_5_safe_residual_sac import load_sac_actor
from steps.step_30_5_sac_evaluation import evaluate_actor
from steps.step_30_6_demo_rehearsal_sac import rare_mask
PROTOCOL=ROOT/"results/step_30_7_corrective_training_protocol_v1.json"; OUTPUT=ROOT/"results/step_30_7_corrective_training_v1.json"; MODELS=ROOT/"results/step_30_7_corrective_actor_candidates_v1"
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def normalized(a): return 2.0*(a-ACTION_LOW)/(ACTION_HIGH-ACTION_LOW)-1.0
def main():
 p=json.loads(PROTOCOL.read_text());
 if OUTPUT.exists() or MODELS.exists(): raise FileExistsError("Refusing to overwrite corrective training")
 torch.manual_seed(int(p["seed"])); np.random.seed(int(p["seed"])); torch.set_num_threads(1); MODELS.mkdir(parents=True)
 runtime=json.loads((ROOT/p["deployment_runtime"]["path"]).read_text()); obs=np.asarray([r["observation"] for r in runtime["rows"]],dtype=np.float32); targets=np.asarray([analytic_expert_action(x) for x in obs],dtype=np.float32)
 demos=np.load(ROOT/p["demonstrations"]["path"]); demo_obs=demos["observations"].astype(np.float32); demo_actions=demos["actions"].astype(np.float32); demo_targets=normalized(demo_actions).astype(np.float32); demo_weights=np.where(rare_mask(demo_obs,demo_actions),float(p["training"]["rare_demo_weight"]),1.0).astype(np.float32)
 calibration=json.loads((ROOT/p["calibration"]["path"]).read_text()); rng=np.random.default_rng(int(p["seed"])); candidates=[]
 for epochs in p["training"]["candidate_epochs"]:
  actor,source=load_sac_actor(ROOT/p["source_model"]["path"]); actor.train();
  for param in actor.parameters(): param.requires_grad_(False)
  for param in actor.mean_head.parameters(): param.requires_grad_(True)
  opt=torch.optim.Adam(actor.mean_head.parameters(),lr=float(p["training"]["learning_rate"])); history=[]
  for epoch in range(int(epochs)):
   losses=[]
   for start in range(0,len(obs),int(p["training"]["batch_size"])):
    ids=rng.integers(0,len(obs),size=min(int(p["training"]["batch_size"]),len(obs)-start)); dids=rng.integers(0,len(demo_obs),size=len(ids))
    xo=torch.as_tensor(obs[ids]); yt=torch.as_tensor(normalized(targets[ids])); xd=torch.as_tensor(demo_obs[dids]); yd=torch.as_tensor(demo_targets[dids]); wd=torch.as_tensor(demo_weights[dids])
    pm=torch.tanh(actor.distribution_parameters(xo)[0]); dm=torch.tanh(actor.distribution_parameters(xd)[0]); pl=torch.square(pm-yt).mean(); rows=torch.square(dm-yd).mean(dim=1); dl=(rows*wd).sum()/wd.sum(); loss=float(p["training"]["deployment_loss_weight"])*pl+dl
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(actor.mean_head.parameters(),float(p["training"]["gradient_clip"])); opt.step(); losses.append(float(loss.detach()))
   history.append(float(np.mean(losses)))
  actor.eval();
  with torch.no_grad(): predicted=actor.deterministic(torch.as_tensor(obs)).numpy()
  pre=obs[:,4]>0.02; local=evaluate_actor(actor,p["development_conditions"],p["development_faults"],calibration,float(p["observation_z_threshold"]))["summary"]
  path=MODELS/f"epochs_{epochs}.pt"; payload=dict(source); payload["actor_state_dict"]={k:v.detach().cpu().clone() for k,v in actor.state_dict().items()}; payload["schema"]="step_30_7_deployment_corrective_actor_v1"; payload["deployment_corrective_training"]={"epochs":int(epochs),"mean_head_only":True,"deployment_rows":len(obs),"source_runtime_sha256":p["deployment_runtime"]["sha256"],"step30_6_shared_sealed_accessed":False}; torch.save(payload,path)
  eligible=bool(local["success_count"]>=int(p["selection"]["minimum_development_success"]) and local["learned_authority_fraction"]>=float(p["selection"]["minimum_development_authority"]) and local["fault_safe_handling_count"]==len(p["development_faults"]) and local["unsafe_event_count"]==0 and float(np.median(predicted[pre,3]))>=float(p["selection"]["minimum_precontact_median_speed_scale"]))
  candidates.append({"epochs":int(epochs),"model_path":path.relative_to(ROOT).as_posix(),"model_sha256":sha(path),"eligible":eligible,"deployment_corrective_mse":float(np.mean((predicted-targets)**2)),"deployment_precontact_median_speed_scale":float(np.median(predicted[pre,3])),"deployment_precontact_p10_speed_scale":float(np.quantile(predicted[pre,3],.1)),"training_loss_first":history[0],"training_loss_last":history[-1],"development":local})
 eligible=[x for x in candidates if x["eligible"]]
 if not eligible: selected=min(candidates,key=lambda x:(-x["development"]["success_count"],-x["deployment_precontact_median_speed_scale"],x["epochs"])); accepted=False
 else: selected=min(eligible,key=lambda x:(x["development"]["median_success_decisions"] or 1e9,x["deployment_corrective_mse"],x["epochs"])); accepted=True
 out={"schema":"step_30_7_corrective_training_v1","date":"2026-08-23","status":"accepted" if accepted else "negative","accepted":accepted,"protocol_sha256":sha(PROTOCOL),"deployment_row_count":len(obs),"step30_6_shared_sealed_accessed":False,"candidates":candidates,"selected_candidate":selected}; OUTPUT.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n"); print(f"STEP_30_7_CORRECTIVE_TRAINING: {'PASS' if accepted else 'NEGATIVE'} selected_epochs={selected['epochs']} dev_success={selected['development']['success_count']}/32 speed={selected['deployment_precontact_median_speed_scale']:.3f}"); return 0 if accepted else 1
if __name__=="__main__": raise SystemExit(main())
