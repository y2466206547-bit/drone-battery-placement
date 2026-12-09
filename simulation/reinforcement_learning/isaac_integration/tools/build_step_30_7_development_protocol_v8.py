#!/usr/bin/env python3
"""Freeze v8 using the selected deployment-corrected actor."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; O=ROOT/"results/step_30_7_development_protocol_v8.json"
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 if O.exists(): raise FileExistsError("Refusing overwrite")
 oldp=ROOT/"results/step_30_7_development_protocol_v7.json"; old=json.loads(oldp.read_text()); tp=ROOT/"results/step_30_7_corrective_training_v1.json"; training=json.loads(tp.read_text()); selected=training["selected_candidate"]
 if not training["accepted"] or selected["epochs"]!=20: raise RuntimeError("v8 selection invalid")
 model=ROOT/selected["model_path"]; runner=ROOT/"tools/run_step_30_7_development_matrix_v8.py"
 payload=dict(old); payload.update({"schema":"step_30_7_development_protocol_v8","status":"frozen_after_deployment_corrective_training_before_v8_execution","v7_protocol_path":oldp.relative_to(ROOT).as_posix(),"v7_protocol_sha256":sha(oldp),"corrective_training_path":tp.relative_to(ROOT).as_posix(),"corrective_training_sha256":sha(tp),"bounded_change":"policy_model_only_selected_by_frozen_corrective_training_rule","policy":{**old["policy"],"model_path":model.relative_to(ROOT).as_posix(),"model_sha256":sha(model),"deployment_corrective_epochs":20,"source_seed":305000},"runner":{"path":runner.relative_to(ROOT).as_posix(),"sha256":sha(runner)},"step30_6_shared_sealed_accessed_for_tuning":False,"next_stop":"run_nominal_pair_then_review_before_remaining_v8_matrix"})
 payload["cases"]=[{**r,"case_id":r["case_id"].replace("step30_7_v7_","step30_7_v8_")} for r in old["cases"]]; O.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n"); print("STEP_30_7_DEVELOPMENT_PROTOCOL_V8: FROZEN (selected corrective actor only)"); return 0
if __name__=="__main__": raise SystemExit(main())
