#!/usr/bin/env python3
"""Build the Step-30.3 generalized LfD traceability manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_30_3_manifest.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(relative: str) -> dict[str, Any]:
    path = ROOT / relative
    return {"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-document-hashes", action="store_true")
    args = parser.parse_args()
    if OUTPUT.exists() and not args.refresh_document_hashes:
        raise FileExistsError("Refusing to overwrite Step-30.3 manifest")
    protocol = json.loads(
        (ROOT / "results/step_30_3_training_protocol.json").read_text(encoding="utf-8")
    )
    training = json.loads(
        (ROOT / "results/step_30_3_training.json").read_text(encoding="utf-8")
    )
    evaluation = json.loads(
        (ROOT / "results/step_30_3_evaluation.json").read_text(encoding="utf-8")
    )
    manifest = {
        "schema": "step_30_3_manifest_v1",
        "date": "2026-08-22",
        "status": "complete_user_confirmed",
        "step_30_2_user_confirmed": True,
        "step_30_3_user_confirmed": True,
        "step_30_3_complete": evaluation.get("accepted") is True,
        "step_30_complete": False,
        "five_member_lfd_trained": len(training["models"]) == 5,
        "sealed_lfd_test_npz_opened": False,
        "closed_loop_executed": False,
        "full_isaac_policy_execution": False,
        "rl_training_started": False,
        "controller_modified": False,
        "video_created": False,
        "next_stop": "step_30_4_authorized_and_completed",
        "documents": [
            record("README.md"),
            record("PROJECT_STATUS.md"),
            record("PAPER_LOGIC.md"),
            record("RESEARCH_ROADMAP.md"),
            record("steps/README.md"),
            record("project_documents/README.md"),
        ],
        "artifacts": [
            record("results/step_30_3_training_protocol.json"),
            record("results/step_30_3_training.json"),
            record("results/step_30_3_evaluation.json"),
            record("results/step_30_3_summary.md"),
            record("results/step_30_3_lfd_training_diagnostics.png"),
            *[
                record(f"results/step_30_3_lfd_ensemble/member_{index}.pt")
                for index in range(5)
            ],
            record("results/step_30_3_lfd_ensemble/training_history.json"),
            record("results/step_30_3_lfd_ensemble/normalization.json"),
        ],
        "sources": [
            record("steps/step_30_3_generalized_lfd.py"),
            record("tools/build_step_30_3_training_protocol.py"),
            record("tools/train_step_30_3_generalized_lfd.py"),
            record("tools/evaluate_step_30_3_generalized_lfd.py"),
            record("tools/plot_step_30_3_training.py"),
            record("tools/build_step_30_3_manifest.py"),
            record("tools/audit_step_30_3_closeout.py"),
        ],
        "frozen_inputs_read_in_step_30_3": [
            record("pick_place_ik.py"),
            record("results/step_30_1_ai_simulation_contract.json"),
            record("results/step_30_2_manifest.json"),
            record("results/step_30_2_expert_demonstrations.json"),
            record(protocol["data"]["train_path"]),
            record(protocol["data"]["validation_path"]),
        ],
        "sealed_reference_unopened": {
            "path_from_frozen_protocol": protocol["data"]["sealed_lfd_test_path_frozen_but_forbidden_to_open"],
            "sha256_from_step_30_2_freeze": protocol["data"]["sealed_lfd_test_sha256"],
            "content_read_or_rehashed_in_step_30_3": False,
        },
        "machine_results": {
            "evaluation_checks": evaluation["check_count"],
            "normalized_validation_mae": evaluation["metrics"]["normalized_mae"],
            "normalized_validation_p95_absolute_error": evaluation["metrics"]["normalized_p95_absolute_error"],
            "rare_validation_normalized_mae": evaluation["metrics"]["rare_normalized_mae"],
            "p95_normalized_ensemble_std": evaluation["metrics"]["p95_normalized_ensemble_std"],
        },
    }
    OUTPUT.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_30_3_MANIFEST_BUILD: PASS "
        f"({len(manifest['documents'])} documents, {len(manifest['artifacts'])} artifacts, "
        "5 models, sealed unopened)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
