#!/usr/bin/env python3
"""Audit every path/hash and stop boundary in the Step31.2 manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MANIFEST = RESULTS / "step_31_2_result_manifest.json"
OUTPUT = RESULTS / "step_31_2_result_manifest_audit.json"


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.2 manifest audit already exists")
    manifest = json.loads(MANIFEST.read_text())
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("schema", manifest["schema"] == "step_31_2_result_manifest_v1")
    check("status_pending_review", manifest["status"] == "implementation_complete_pending_user_review_before_step31_3_training")
    check("step31_1_confirmed", manifest["step31_1_user_confirmed"] is True)
    check("step31_2_complete", manifest["step31_2_complete"] is True)
    check("step31_3_not_authorized", manifest["step31_3_authorized"] is False)
    check("backend_implemented", manifest["algorithm_backend_implemented"] is True)
    check("no_training_sim_gui_model", not any(manifest[key] for key in ["formal_training_executed", "simulation_executed", "gui_or_video_executed", "model_or_checkpoint_written"]))
    check("document_count", len(manifest["documents"]) == 6)
    check("artifact_count", len(manifest["artifacts"]) == 5)
    check("source_count", len(manifest["sources"]) == 6)
    check("frozen_input_count", len(manifest["frozen_inputs"]) == 5)
    machine = manifest["machine_results"]
    check("unit_64", machine["unit_tests"] == "64_of_64")
    check("audit_61", machine["backend_audit"] == "61_of_61")
    check("synthetic_steps_three", machine["synthetic_optimizer_steps"] == 3)
    check("real_train_zero", machine["real_train_gradient_updates"] == 0)
    check("validation_false", machine["validation_loaded"] is False)
    check("sealed_false", machine["sealed_loaded_or_hashed"] is False)
    check("numeric_not_adopted", manifest["numeric_boundary"] == "unit_test_values_are_not_step31_3_adopted_hyperparameters")
    for group in ["documents", "artifacts", "sources", "frozen_inputs"]:
        for row in manifest[group]:
            path = ROOT / row["path"]
            check(f"exists_{row['path']}", path.is_file())
            check(f"bytes_{row['path']}", path.stat().st_size == row["bytes"])
            check(f"sha256_{row['path']}", hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"])

    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_31_2_result_manifest_audit_v1",
        "date": "2026-08-27",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "checks": checks,
        "next_gate": manifest["frozen_next_gate"],
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_31_2_RESULT_MANIFEST_AUDIT: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
