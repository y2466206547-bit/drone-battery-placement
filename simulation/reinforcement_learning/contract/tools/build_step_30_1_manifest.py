#!/usr/bin/env python3
"""Build the first Step-30.1 traceability manifest after document sync."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_30_1_manifest.json"


def record(relative: str) -> dict[str, str]:
    path = ROOT / relative
    return {
        "path": relative,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh-document-hashes",
        action="store_true",
        help="Refresh the confirmed Step-30.1 manifest after living-document synchronization",
    )
    args = parser.parse_args()
    if OUTPUT.exists() and not args.refresh_document_hashes:
        raise FileExistsError("Refusing to overwrite the Step-30.1 formal manifest")
    evaluation = json.loads(
        (ROOT / "results/step_30_1_contract_evaluation.json").read_text(encoding="utf-8")
    )
    environment = json.loads(
        (ROOT / "results/step_30_1_environment_audit.json").read_text(encoding="utf-8")
    )
    manifest = {
        "schema": "step_30_1_manifest_v1",
        "date": "2026-08-20",
        "status": "complete_user_confirmed",
        "step_30_started": True,
        "step_30_1_complete": bool(
            evaluation.get("accepted") is True
            and environment.get("accepted") is True
        ),
        "step_30_complete": False,
        "training_started": False,
        "new_demonstrations_collected": False,
        "controller_modified": False,
        "video_created": False,
        "user_review_confirmed": True,
        "user_review_confirmation_date": "2026-08-22",
        "next_stop": "step_30_2_authorized_and_completed",
        "documents": [
            record("README.md"),
            record("PROJECT_STATUS.md"),
            record("PAPER_LOGIC.md"),
            record("RESEARCH_ROADMAP.md"),
            record("steps/README.md"),
            record("project_documents/README.md"),
        ],
        "step_30_1_artifacts": [
            record("results/step_30_definition.md"),
            record("results/step_30_1_ai_simulation_contract.json"),
            record("results/step_30_1_environment_audit.json"),
            record("results/step_30_1_contract_evaluation.json"),
            record("results/step_30_1_summary.md"),
            record("tools/audit_step_30_1_environment.py"),
            record("tools/evaluate_step_30_1_contract.py"),
            record("tools/build_step_30_1_manifest.py"),
            record("tools/audit_step_30_1_closeout.py"),
        ],
        "frozen_inputs": [
            record("pick_place_ik.py"),
            record("results/step_29_unified_ablation_validation.json"),
            record("results/step_29_unified_ablation_closeout_summary.md"),
            record("results/step_29_execution_manifest.json"),
        ],
        "environment_audit_accepted": environment.get("accepted"),
        "contract_evaluation_accepted": evaluation.get("accepted"),
        "contract_evaluation_check_count": evaluation.get("check_count"),
    }
    OUTPUT.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_30_1_MANIFEST_BUILD: PASS "
        f"({len(manifest['documents'])} documents, "
        f"{len(manifest['step_30_1_artifacts'])} artifacts, "
        f"{len(manifest['frozen_inputs'])} frozen inputs)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
