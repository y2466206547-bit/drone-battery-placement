#!/usr/bin/env python3
"""Freeze Step-30.7 v3 after the v2 prepare-only provenance failure."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/"results/step_30_7_development_protocol_v3.json"
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if OUTPUT.exists(): raise FileExistsError("Refusing to overwrite Step30.7 v3 protocol")
    v2_path=ROOT/"results/step_30_7_development_protocol_v2.json"; v2=json.loads(v2_path.read_text())
    failure_path=ROOT/"results/step_30_7_v2_preexecution_failure.json"; failure=json.loads(failure_path.read_text())
    if failure["physics_run_count"]!=0 or failure["raw_directory_created"]: raise RuntimeError("v3 boundary invalid")
    runner=ROOT/"tools/run_step_30_7_development_matrix_v3.py"
    payload=dict(v2); payload.update({
        "schema":"step_30_7_development_protocol_v3",
        "status":"frozen_after_v2_preexecution_failure_before_v3_execution",
        "v2_protocol_path":v2_path.relative_to(ROOT).as_posix(),"v2_protocol_sha256":sha(v2_path),
        "v2_preexecution_failure_path":failure_path.relative_to(ROOT).as_posix(),"v2_preexecution_failure_sha256":sha(failure_path),
        "v2_physics_run_count":0,
        "bounded_change":"runner_entrypoint_hash_provenance_only",
        "runner":{"path":runner.relative_to(ROOT).as_posix(),"sha256":sha(runner)},
        "next_stop":"complete_v3_matrix_then_review_before_any_control_change_or_step_30_8",
    })
    payload["cases"]=[{**row,"case_id":row["case_id"].replace("step30_7_v2_","step30_7_v3_")} for row in v2["cases"]]
    OUTPUT.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n")
    print("STEP_30_7_DEVELOPMENT_PROTOCOL_V3: FROZEN (runner provenance only; same controller and 12 runs)")
    return 0
if __name__=="__main__": raise SystemExit(main())
