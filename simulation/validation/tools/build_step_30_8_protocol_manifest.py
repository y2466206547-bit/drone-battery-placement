#!/usr/bin/env python3
"""Build the frozen-unexecuted Step 30.8 protocol checkpoint manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_30_8_protocol_manifest.json"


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
        raise FileExistsError("Refusing to overwrite Step-30.8 protocol manifest")
    protocol = json.loads((ROOT / "results/step_30_8_protocol.json").read_text(encoding="utf-8"))
    audit = json.loads((ROOT / "results/step_30_8_protocol_audit.json").read_text(encoding="utf-8"))
    documents = [
        "README.md", "PROJECT_STATUS.md", "PAPER_LOGIC.md",
        "RESEARCH_ROADMAP.md", "steps/README.md", "project_documents/README.md",
    ]
    artifacts = [
        "results/step_30_8_interface_preflight.json",
        "results/step_30_8_protocol.json",
        "results/step_30_8_protocol_audit.json",
        "results/step_30_8_protocol_summary.md",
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
    manifest = {
        "schema": "step_30_8_protocol_manifest_v1",
        "date": "2026-08-24",
        "status": "protocol_frozen_unexecuted_pending_user_review",
        "step_30_8_protocol_complete": True,
        "step_30_8_execution_opened": False,
        "step_30_8_complete": False,
        "step_30_complete": False,
        "video_created": False,
        "next_stop": "user_review_before_step_30_8_matrix_execution",
        "documents": [record(path) for path in documents],
        "artifacts": [record(path) for path in artifacts],
        "sources": [record(path) for path in sources],
        "frozen_inputs": [record(path) for path in frozen_inputs],
        "machine_state": {
            "protocol_sha256": sha256(ROOT / "results/step_30_8_protocol.json"),
            "protocol_audit": f"{audit['passed_count']}_of_{audit['check_count']}",
            "supported_condition_count": protocol["conditions"]["supported_count"],
            "fault_condition_count": protocol["conditions"]["fault_count"],
            "policy_member_count": protocol["comparison"]["member_total"],
            "planned_episode_count": protocol["comparison"]["planned_total_episode_count"],
            "bootstrap_draws": protocol["statistics"]["bootstrap_draws"],
            "prior_condition_seed_overlap_count": protocol["conditions"]["prior_condition_seed_overlap_count"],
            "formal_outputs_absent": all(not (ROOT / relative).exists() for relative in protocol["outputs"].values()),
            "shared_sealed_used": False,
        },
    }
    OUTPUT.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("STEP_30_8_PROTOCOL_MANIFEST_BUILD: PASS (6 documents, 4 artifacts, 10 sources, execution unopened)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
