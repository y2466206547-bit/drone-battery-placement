#!/usr/bin/env python3
"""Build the Step 30.7 complete-development-integration manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_30_7_manifest.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(relative: str) -> dict:
    path = ROOT / relative
    return {"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-document-hashes", action="store_true")
    args = parser.parse_args()
    if OUTPUT.exists() and not args.refresh_document_hashes:
        raise FileExistsError("Refusing to overwrite Step-30.7 manifest")

    evidence = json.loads((ROOT / "results/step_30_7_composite_evidence.json").read_text(encoding="utf-8"))
    closeout = json.loads((ROOT / "results/step_30_7_closeout_audit.json").read_text(encoding="utf-8"))
    fault_audit = json.loads((ROOT / "results/step_30_7_v8_fault_semantic_audit.json").read_text(encoding="utf-8"))
    documents = [
        "README.md",
        "PROJECT_STATUS.md",
        "PAPER_LOGIC.md",
        "RESEARCH_ROADMAP.md",
        "steps/README.md",
        "project_documents/README.md",
    ]
    artifacts = sorted(
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "results").rglob("*")
        if path.is_file()
        and (path.name.startswith("step_30_7") or "step_30_7_" in path.parent.as_posix())
        and path != OUTPUT
    )
    sources = sorted(
        path.relative_to(ROOT).as_posix()
        for folder in (ROOT / "steps", ROOT / "tools")
        for path in folder.rglob("*step_30_7*.py")
        if path.is_file() and path.name not in {"build_step_30_7_manifest.py", "audit_step_30_7_checkpoint.py"}
    )
    sources += [
        "tools/build_step_30_7_manifest.py",
        "tools/audit_step_30_7_checkpoint.py",
        "tools/audit_current_project_sync.py",
    ]
    sources = sorted(set(sources))
    frozen_inputs = [
        "pick_place_ik.py",
        "results/step_30_definition.md",
        "results/step_30_1_ai_simulation_contract.json",
        "results/step_30_2_expert_demonstrations/train.npz",
        "results/step_30_6_manifest.json",
        "results/step_30_6_shared_sealed_analysis.json",
        "results/step_30_5_30_6_shared_sealed_open_marker.json",
        "results/step_28_8_quality_residual_model.json",
    ]
    aggregate = evidence["accepted_composite"]
    paired = evidence["paired_descriptive_analysis"]
    manifest = {
        "schema": "step_30_7_manifest_v1",
        "date": "2026-08-23",
        "status": "complete_development_integration_pending_user_review",
        "step_30_7_complete": True,
        "step_30_complete": False,
        "full_isaac_policy_execution": True,
        "parent_controller_modified": False,
        "video_created": False,
        "negative_evidence_preserved": True,
        "step30_6_shared_sealed_used_for_tuning": False,
        "composite_is_single_sealed_matrix": False,
        "next_stop": "user_review_before_step_30_8",
        "documents": [record(path) for path in documents],
        "artifacts": [record(path) for path in artifacts],
        "sources": [record(path) for path in sources],
        "frozen_inputs": [record(path) for path in frozen_inputs],
        "machine_results": {
            "logical_case_count": aggregate["logical_case_count"],
            "supported_successes": f"{aggregate['supported_success_count']}_of_{aggregate['supported_run_count']}",
            "fault_safe_rejections": f"{aggregate['fault_safe_rejection_count']}_of_{aggregate['fault_run_count']}",
            "unsafe_run_count": aggregate["unsafe_run_count"],
            "minimum_learned_authority_fraction": aggregate["minimum_learned_authority_fraction"],
            "maximum_learned_axial_force_n": aggregate["maximum_learned_axial_force_n"],
            "minimum_learned_clearance_mm": aggregate["minimum_learned_clearance_mm"],
            "learned_slower_pairs": f"{paired['learned_slower_pair_count']}_of_{paired['pair_count']}",
            "median_learned_minus_analytic_decision_fraction": paired["median_learned_minus_analytic_decision_fraction"],
            "closeout_audit": f"{closeout['passed_count']}_of_{closeout['check_count']}",
            "fault_semantic_audit": f"{fault_audit['passed_count']}_of_{fault_audit['check_count']}",
            "v8_original_status": evidence["source_files"]["v8_result"]["original_status"],
            "v8_original_accepted": evidence["source_files"]["v8_result"]["accepted"],
            "v9_accepted": evidence["source_files"]["v9_result"]["accepted"],
            "physical_runs_v8_plus_v9": evidence["development_chronology"]["total_physical_runs_v8_plus_v9"],
        },
    }
    OUTPUT.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_7_MANIFEST_BUILD: PASS ({len(artifacts)} artifacts, {len(sources)} sources)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
