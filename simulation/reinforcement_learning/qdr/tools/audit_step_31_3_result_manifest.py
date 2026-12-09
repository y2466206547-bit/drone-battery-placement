#!/usr/bin/env python3
"""Audit every path/hash and stop boundary in the Step31.3 manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MANIFEST = RESULTS / "step_31_3_result_manifest.json"
OUTPUT = RESULTS / "step_31_3_result_manifest_audit.json"


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.3 manifest audit already exists")
    manifest = json.loads(MANIFEST.read_text())
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("schema", manifest["schema"] == "step_31_3_result_manifest_v1")
    check("status_pending_review", manifest["status"] == "bounded_development_complete_directional_pass_pending_user_review_before_step31_4")
    check("step31_2_confirmed", manifest["step31_2_user_confirmed"] is True)
    check("step31_3_complete", manifest["step31_3_complete"] is True)
    check("step31_4_not_authorized", manifest["step31_4_authorized"] is False)
    check("formal_false", manifest["formal_five_seed_training_executed"] is False)
    check("sealed_false", manifest["old_or_future_sealed_used"] is False)
    check("isaac_false", manifest["full_isaac_simulation_executed"] is False)
    check("gui_video_false", manifest["gui_or_video_executed"] is False)
    check("document_count", len(manifest["documents"]) == 6)
    check("artifact_count", len(manifest["artifacts"]) == 9)
    check("source_count", len(manifest["sources"]) == 10)
    check("frozen_input_count", len(manifest["frozen_inputs"]) == 6)
    check("development_model_count", len(manifest["development_models"]) == 4)
    machine = manifest["machine_results"]
    check("protocol_80", machine["protocol_audit"] == "80_of_80")
    check("environment_steps_160000", machine["environment_steps"] == 160000)
    check("online_updates_79492", machine["online_updates"] == 79492)
    check("training_unsafe_zero", machine["training_unsafe_events"] == 0)
    check("evaluation_77", machine["independent_evaluation"] == "77_of_77")
    check("result_audit_70", machine["result_audit"] == "70_of_70")
    check("selected_050", machine["selected_candidate_id"] == "demo_fraction_050")
    check("selected_success_64", machine["selected_seed_success_total"] == 64)
    check("selected_faults_16", machine["selected_fault_safe_total"] == 16)
    check("selected_unsafe_zero", machine["selected_unsafe_events"] == 0)
    check("selected_median_reduction", machine["selected_median_seed_reduction"] > 0.149)
    check("selected_minimum_reduction", machine["selected_minimum_seed_reduction"] > 0.144)
    check("directional_pass", machine["directional_gate_pass"] is True)
    check("claim_boundary", manifest["claim_boundary"] == "directional_development_evidence_not_formal_H31_A_or_H31_B_confirmation")
    check("next_gate", manifest["frozen_next_gate"] == "user_review_before_step31_4_formal_five_seed_training")
    for group in ["documents", "artifacts", "sources", "frozen_inputs", "development_models"]:
        for row in manifest[group]:
            path = ROOT / row["path"]
            check(f"exists_{row['path']}", path.is_file())
            check(f"bytes_{row['path']}", path.stat().st_size == row["bytes"])
            check(f"sha256_{row['path']}", hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"])

    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_31_3_result_manifest_audit_v1", "date": "2026-08-27",
        "passed": passed, "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks), "checks": checks, "next_gate": manifest["frozen_next_gate"],
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_31_3_RESULT_MANIFEST_AUDIT: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
