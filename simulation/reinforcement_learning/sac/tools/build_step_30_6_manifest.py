#!/usr/bin/env python3
"""Build the Step-30.6 completed one-shot shared-sealed manifest."""

from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/"results/step_30_6_manifest.json"
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def record(relative):
    path=ROOT/relative
    return {"path":relative,"sha256":sha(path),"bytes":path.stat().st_size}

def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--refresh-document-hashes",action="store_true"); args=parser.parse_args()
    if OUTPUT.exists() and not args.refresh_document_hashes: raise FileExistsError("Refusing to overwrite Step-30.6 manifest")
    training=json.loads((ROOT/"results/step_30_6_rehearsal_training.json").read_text())
    sealed=json.loads((ROOT/"results/step_30_6_shared_sealed_analysis.json").read_text())
    sealed_audit=json.loads((ROOT/"results/step_30_6_shared_sealed_result_audit.json").read_text())
    documents=["README.md","PROJECT_STATUS.md","PAPER_LOGIC.md","RESEARCH_ROADMAP.md","steps/README.md","project_documents/README.md"]
    artifacts=sorted(
        path.relative_to(ROOT).as_posix() for path in (ROOT/"results").rglob("*")
        if path.is_file() and (path.name.startswith("step_30_6") or "step_30_6_" in path.parent.as_posix()) and path != OUTPUT
    )
    marker="results/step_30_5_30_6_shared_sealed_open_marker.json"
    if marker not in artifacts: artifacts.append(marker)
    artifacts=sorted(artifacts)
    sources=sorted(
        path.relative_to(ROOT).as_posix() for folder in (ROOT/"steps",ROOT/"tools") for path in folder.glob("*step_30_6*.py")
        if path.is_file() and path.name not in {"build_step_30_6_manifest.py","audit_step_30_6_checkpoint.py"}
    )
    sources += ["tools/build_step_30_6_manifest.py","tools/audit_step_30_6_checkpoint.py"]
    manifest={
        "schema":"step_30_6_sealed_manifest_v2","date":"2026-08-23","status":"complete_one_shot_shared_sealed_pending_user_review",
        "step_30_6_training_complete":True,"step_30_6_shared_sealed_complete":True,"step_30_complete":False,
        "scratch_models_frozen":5,"naive_lfd_init_models_frozen":5,"lfd_rehearsal_models_frozen":5,
        "shared_sealed_conditions_executed":True,"shared_sealed_execution_count":1,"shared_sealed_rerun_allowed":False,
        "full_isaac_policy_execution":False,"controller_modified":False,"video_created":False,
        "next_stop":"user_review_before_step_30_7",
        "documents":[record(x) for x in documents],"artifacts":[record(x) for x in artifacts],"sources":[record(x) for x in sources],
        "frozen_inputs":[record(x) for x in ["results/step_30_5_training_v4.json","results/step_30_5_training_protocol_v4.json","results/step_30_5_30_6_shared_sealed_conditions.json","results/step_30_2_expert_demonstrations/train.npz"]],
        "machine_results":{
            "selected_success_counts":training["aggregate"]["selected_success_counts"],
            "selected_authority":training["aggregate"]["selected_learning_authority_fractions"],
            "median_paired_decision_reduction_fraction":training["aggregate"]["median_paired_decision_reduction_fraction"],
            "unsafe_event_count":training["aggregate"]["unsafe_event_count"],
            "environment_steps_total_final_arm":training["aggregate"]["environment_steps_total"],
            "gradient_updates_total_final_arm":training["aggregate"]["gradient_updates_total"],
            "independent_evaluation":"33_of_33","presealed_result_audit":"19_of_19","paired_bootstrap_draws":100000,
            "shared_sealed_reference_successes":sealed["success"]["reference_successes"],
            "shared_sealed_method_successes":sealed["success"]["method_successes"],
            "shared_sealed_success_rate_difference_ci95":sealed["success"]["hierarchical_bootstrap_method_minus_reference_rate_ci95"],
            "shared_sealed_decision_savings_ci95":sealed["decision_efficiency"]["hierarchical_bootstrap_reference_minus_method_median_ci95"],
            "shared_sealed_reliability_preserved":sealed["success"]["reliability_preserved_by_frozen_rule"],
            "shared_sealed_decision_efficiency_supported":sealed["decision_efficiency"]["independent_efficiency_supported_by_frozen_rule"],
            "shared_sealed_unsafe_events":[sealed["force"]["reference_unsafe_events"],sealed["force"]["method_unsafe_events"]],
            "shared_sealed_result_audit":f"{sealed_audit['passed_count']}_of_{sealed_audit['check_count']}",
        },
    }
    OUTPUT.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
    print(f"STEP_30_6_MANIFEST_BUILD: PASS ({len(manifest['artifacts'])} artifacts, {len(manifest['sources'])} sources, sealed executed once)")
    return 0
if __name__=="__main__": raise SystemExit(main())
