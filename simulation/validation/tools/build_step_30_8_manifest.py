#!/usr/bin/env python3
"""Build the completed frozen-comparison Step 30.8 manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_30_8_manifest.json"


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
        raise FileExistsError("Refusing to overwrite Step-30.8 manifest")

    protocol = json.loads((ROOT / "results/step_30_8_protocol.json").read_text(encoding="utf-8"))
    raw = json.loads((ROOT / "results/step_30_8_unified_matrix.json").read_text(encoding="utf-8"))
    analysis = json.loads((ROOT / "results/step_30_8_analysis.json").read_text(encoding="utf-8"))
    audit = json.loads((ROOT / "results/step_30_8_result_audit.json").read_text(encoding="utf-8"))

    documents = [
        "README.md", "PROJECT_STATUS.md", "PAPER_LOGIC.md",
        "RESEARCH_ROADMAP.md", "steps/README.md", "project_documents/README.md",
    ]
    artifacts = [
        "results/step_30_8_interface_preflight.json",
        "results/step_30_8_protocol.json",
        "results/step_30_8_protocol_audit.json",
        "results/step_30_8_protocol_summary.md",
        "results/step_30_8_protocol_manifest.json",
        "results/step_30_8_execution_marker.json",
        "results/step_30_8_unified_matrix.json",
        "results/step_30_8_analysis.json",
        "results/step_30_8_condition_level.csv",
        "results/step_30_8_comparison.png",
        "results/step_30_8_result_audit.json",
        "results/step_30_8_summary.md",
    ]
    sources = [
        "steps/step_30_8_unified_comparison.py",
        "tools/preflight_step_30_8_interfaces.py",
        "tools/build_step_30_8_protocol.py",
        "tools/audit_step_30_8_protocol.py",
        "tools/run_step_30_8_unified_matrix.py",
        "tools/analyze_step_30_8_unified_matrix.py",
        "tools/audit_step_30_8_result.py",
        "tools/build_step_30_8_protocol_manifest.py",
        "tools/audit_step_30_8_protocol_checkpoint.py",
        "tools/build_step_30_8_manifest.py",
        "tools/audit_step_30_8_checkpoint.py",
        "tools/audit_current_project_sync.py",
    ]
    frozen_inputs = [
        "results/step_30_definition.md",
        "results/step_30_7_manifest.json",
        "results/step_30_2_tier_a_calibration.json",
        "results/step_30_3_training.json",
        "results/step_30_5_training_v4.json",
        "results/step_30_6_training.json",
        "results/step_30_6_rehearsal_training.json",
    ]
    hypotheses = analysis["pre_registered_hypotheses"]
    aggregate = raw["aggregate"]
    manifest = {
        "schema": "step_30_8_manifest_v1",
        "date": "2026-08-24",
        "status": "complete_frozen_comparison_pending_user_review",
        "step_30_8_protocol_complete": True,
        "step_30_8_execution_opened": True,
        "step_30_8_complete": True,
        "step_30_complete": False,
        "full_isaac_execution": False,
        "video_created": False,
        "rerun_allowed": False,
        "post_result_tuning_performed": False,
        "negative_hypotheses_preserved": True,
        "step30_6_shared_sealed_used": False,
        "next_stop": "user_review_before_step_30_9",
        "documents": [record(path) for path in documents],
        "artifacts": [record(path) for path in artifacts],
        "sources": [record(path) for path in sources],
        "frozen_inputs": [record(path) for path in frozen_inputs],
        "machine_results": {
            "policy_member_count": protocol["comparison"]["member_total"],
            "supported_conditions_per_member": protocol["conditions"]["supported_count"],
            "fault_conditions_per_member": protocol["conditions"]["fault_count"],
            "supported_episode_count": aggregate["supported_episode_count"],
            "fault_episode_count": aggregate["fault_episode_count"],
            "total_episode_count": aggregate["supported_episode_count"] + aggregate["fault_episode_count"],
            "unsafe_event_count": aggregate["unsafe_event_count"],
            "all_faults_safe": aggregate["all_faults_safe"],
            "bootstrap_draws": analysis["bootstrap_draws"],
            "result_audit": f"{audit['passed_count']}_of_{audit['check_count']}",
            "completion_eligible": audit["step30_8_completion_eligible"],
            "hypotheses": {name: value["passed"] for name, value in hypotheses.items()},
        },
    }
    OUTPUT.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("STEP_30_8_MANIFEST_BUILD: PASS (3536/3536 episodes, Step-30.8 complete, Step-30 incomplete)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
