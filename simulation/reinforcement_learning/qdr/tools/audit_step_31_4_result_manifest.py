#!/usr/bin/env python3
"""Audit every path/hash and stop boundary in the Step31.4 manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MANIFEST = RESULTS / "step_31_4_result_manifest.json"
OUTPUT = RESULTS / "step_31_4_result_manifest_audit.json"


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.4 manifest audit already exists")
    manifest = json.loads(MANIFEST.read_text())
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("schema", manifest["schema"] == "step_31_4_result_manifest_v1")
    check("status", manifest["status"] == "formal_five_seed_training_complete_ready_for_user_review_before_step31_5")
    check("step31_3_confirmed", manifest["step31_3_user_confirmed"] is True)
    check("step31_4_complete", manifest["step31_4_complete"] is True)
    check("step31_5_not_authorized", manifest["step31_5_authorized"] is False)
    check("sealed_false", manifest["one_shot_sealed_generated_or_opened"] is False and manifest["old_sealed_used"] is False)
    check("isaac_false", manifest["full_isaac_simulation_executed"] is False)
    check("gui_video_false", manifest["gui_or_video_executed"] is False)
    check("document_count", len(manifest["documents"]) == 6)
    check("artifact_count", len(manifest["artifacts"]) == 9)
    check("source_count", len(manifest["sources"]) == 10)
    check("frozen_input_count", len(manifest["frozen_inputs"]) == 10)
    check("formal_model_count", len(manifest["formal_models"]) == 5)
    machine = manifest["machine_results"]
    check("protocol_84", machine["protocol_audit"] == "84_of_84")
    check("steps_400000", machine["environment_steps"] == 400_000)
    check("updates_199365", machine["online_updates"] == 199_365)
    check("training_unsafe_zero", machine["training_unsafe_events"] == 0)
    check("evaluation_100", machine["independent_evaluation"] == "100_of_100")
    check("result_audit_81", machine["result_audit"] == "81_of_81")
    check("selected_steps", machine["selected_steps"] == [20_000, 10_000, 10_000, 5_000, 10_000])
    check("eligible_five", machine["eligible_seed_count"] == 5)
    check("success_160", machine["selected_success_total"] == 160)
    check("faults_40", machine["development_fault_safe_total"] == 40)
    check("unsafe_zero", machine["selected_unsafe_events"] == 0)
    check("median_reduction", abs(machine["median_seed_reduction"] - 0.15408320493066255) < 1e-15)
    check("minimum_reduction", abs(machine["minimum_seed_reduction"] - 0.12923076923076923) < 1e-15)
    check("readiness_pass", machine["formal_readiness_gate_pass"] is True)
    check("claim_boundary", manifest["claim_boundary"] == "formal_models_frozen_but_H31_A_to_H31_E_require_step31_5_one_shot_sealed")
    check("next_gate", manifest["frozen_next_gate"] == "user_review_before_step31_5_one_shot_sealed")
    for group in ["documents", "artifacts", "sources", "frozen_inputs", "formal_models"]:
        for row in manifest[group]:
            path = ROOT / row["path"]
            check(f"exists_{row['path']}", path.is_file())
            check(f"bytes_{row['path']}", path.stat().st_size == row["bytes"])
            check(f"sha256_{row['path']}", hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"])

    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_31_4_result_manifest_audit_v1", "date": "2026-08-27",
        "passed": passed, "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks), "checks": checks, "next_gate": manifest["frozen_next_gate"],
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_31_4_RESULT_MANIFEST_AUDIT: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
