#!/usr/bin/env python3
"""Audit every file/hash and frozen boundary in the Step31.5 manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MANIFEST = RESULTS / "step_31_5_result_manifest.json"
OUTPUT = RESULTS / "step_31_5_result_manifest_audit.json"


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.5 manifest audit already exists")
    manifest = json.loads(MANIFEST.read_text())
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("schema", manifest["schema"] == "step_31_5_result_manifest_v1")
    check("status", manifest["status"] == "one_shot_sealed_complete_negative_or_mixed_step31_6_not_authorized")
    check("authorized", manifest["user_authorized_step31_5"] is True)
    check("opened_once", manifest["one_shot_sealed_opened"] is True and manifest["rerun_allowed"] is False)
    check("no_postchange", manifest["post_result_training_tuning_selection_or_threshold_change"] is False)
    check("step31_6_closed", manifest["step31_6_authorized"] is False)
    check("no_full_isaac_gui_video", manifest["full_isaac_gui_video_executed"] is False)
    check("document_count", len(manifest["documents"]) == 6)
    check("artifact_count", len(manifest["artifacts"]) == 11)
    check("source_count", len(manifest["sources"]) == 8)
    check("previous_count", len(manifest["previous_frozen_inputs"]) == 4)
    check("model_count", len(manifest["evaluated_model_files"]) == 30)
    machine = manifest["machine_results"]
    check("protocol_123", machine["protocol_audit"] == "123_of_123")
    check("members_32", machine["policy_members"] == 32)
    check("episodes", machine["supported_episodes"] == 6144 and machine["fault_episodes"] == 512)
    check("unsafe_zero", machine["unsafe_events"] == 0)
    check("audit_401", machine["result_audit"] == "401_of_401")
    check("counts", machine["qdr_success"] == 943 and machine["teacher_success"] == 959)
    check("success_difference", abs(machine["success_difference"] + 0.016666666666666607) < 1e-15)
    check("success_ci", machine["success_difference_ci95"] == [-0.034375, -0.003125])
    check("decision_saving", machine["decision_saving_median"] == 44.0)
    check("relative", abs(machine["relative_decision_improvement"] - 0.14332247557003258) < 1e-15)
    check("decision_ci", machine["decision_saving_ci95"] == [42.5, 47.0])
    check("hypotheses", machine["H31_A_pass"] is False and machine["H31_B_pass"] is True and machine["H31_D_pass"] is True and machine["H31_E_pass"] is True and machine["strong_positive_claim_pass"] is False)
    check("claim", manifest["frozen_claim"] == "qdr_improves_efficiency_and_step30_rehearsal_reliability_but_does_not_meet_teacher_reliability_noninferiority")
    check("mechanism", manifest["mechanism_boundary"] == "demo_critic_replay_supported_q_filter_overall_advantage_not_supported")
    check("next_gate", manifest["frozen_next_gate"] == "user_review_then_step31_7_paper_evidence_package_step31_6_skipped")
    for group in ["documents", "artifacts", "sources", "previous_frozen_inputs", "evaluated_model_files"]:
        for row in manifest[group]:
            path = ROOT / row["path"]
            check(f"exists_{row['path']}", path.is_file())
            check(f"bytes_{row['path']}", path.stat().st_size == row["bytes"])
            check(f"sha256_{row['path']}", hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"])
    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_31_5_result_manifest_audit_v1", "date": "2026-08-27",
        "passed": passed, "passed_count": sum(row["passed"] for row in checks), "check_count": len(checks),
        "checks": checks, "step31_6_authorized": False, "next_gate": manifest["frozen_next_gate"],
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_31_5_RESULT_MANIFEST_AUDIT: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
