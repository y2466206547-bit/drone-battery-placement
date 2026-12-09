#!/usr/bin/env python3
"""Audit every path/hash and stop boundary in the Step31.4-A manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MANIFEST = RESULTS / "step_31_4a_result_manifest.json"
OUTPUT = RESULTS / "step_31_4a_result_manifest_audit.json"


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.4-A manifest audit already exists")
    manifest = json.loads(MANIFEST.read_text())
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("schema", manifest["schema"] == "step_31_4a_result_manifest_v1")
    check("status", manifest["status"] == "formal_causal_ablations_frozen_ready_for_user_review_before_step31_5")
    check("step31_4_complete", manifest["step31_4_complete"] is True)
    check("step31_4a_complete", manifest["step31_4a_complete"] is True)
    check("step31_5_not_authorized", manifest["step31_5_authorized"] is False)
    check("sealed_false", manifest["one_shot_sealed_generated_or_opened"] is False and manifest["old_sealed_used"] is False)
    check("isaac_false", manifest["full_isaac_simulation_executed"] is False)
    check("gui_video_false", manifest["gui_or_video_executed"] is False)
    check("document_count", len(manifest["documents"]) == 6)
    check("artifact_count", len(manifest["artifacts"]) == 11)
    check("source_count", len(manifest["sources"]) == 10)
    check("frozen_input_count", len(manifest["frozen_inputs"]) == 10)
    check("ablation_model_count", len(manifest["ablation_models"]) == 10)
    machine = manifest["machine_results"]
    check("protocol_74", machine["protocol_audit"] == "74_of_74")
    check("steps_800000", machine["environment_steps"] == 800_000)
    check("updates_398730", machine["online_updates"] == 398_730)
    check("training_unsafe_zero", machine["training_unsafe_events"] == 0)
    check("evaluation_189", machine["independent_evaluation"] == "189_of_189")
    check("result_audit_117", machine["result_audit"] == "117_of_117")
    no_q = machine["without_q_filter"]
    no_demo = machine["without_demo_critic_replay"]
    check("no_q_steps", no_q["selected_steps"] == [20_000, 5_000, 10_000, 5_000, 10_000])
    check("no_q_success", no_q["success_total"] == 160)
    check("no_q_median", abs(no_q["median_reduction"] - 0.1559633027522936) < 1e-15)
    check("no_q_minimum", abs(no_q["minimum_reduction"] - 0.1276923076923077) < 1e-15)
    check("no_q_full_better_two", no_q["full_better_efficiency_seed_count"] == 2)
    check("no_demo_steps", no_demo["selected_steps"] == [60_000, 10_000, 20_000, 30_000, 60_000])
    check("no_demo_success", no_demo["success_total"] == 157)
    check("no_demo_median", abs(no_demo["median_reduction"] - 0.13803680981595093) < 1e-15)
    check("no_demo_minimum", abs(no_demo["minimum_reduction"] - 0.12461538461538461) < 1e-15)
    check("no_demo_full_better_five", no_demo["full_better_efficiency_seed_count"] == 5)
    check("readiness_pass", machine["sealed_readiness_pass"] is True)
    check("claim_boundary", manifest["claim_boundary"] == "matched_development_mechanism_evidence_not_independent_sealed_effect")
    check("honest_interpretation", manifest["frozen_interpretation"] == "demo_critic_replay_supported_q_filter_efficiency_not_supported_on_development")
    check("next_gate", manifest["frozen_next_gate"] == "user_review_before_step31_5_one_shot_sealed")
    for group in ["documents", "artifacts", "sources", "frozen_inputs", "ablation_models"]:
        for row in manifest[group]:
            path = ROOT / row["path"]
            check(f"exists_{row['path']}", path.is_file())
            check(f"bytes_{row['path']}", path.stat().st_size == row["bytes"])
            check(f"sha256_{row['path']}", hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"])

    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_31_4a_result_manifest_audit_v1", "date": "2026-08-27",
        "passed": passed, "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks), "checks": checks, "next_gate": manifest["frozen_next_gate"],
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_31_4A_RESULT_MANIFEST_AUDIT: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
