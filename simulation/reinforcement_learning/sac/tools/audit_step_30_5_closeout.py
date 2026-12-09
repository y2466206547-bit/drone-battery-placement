#!/usr/bin/env python3
"""Audit the Step-30.5 tuned positive-result closeout."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    manifest = json.loads((ROOT / "results/step_30_5_manifest.json").read_text(encoding="utf-8"))
    training = json.loads((ROOT / "results/step_30_5_training_v4.json").read_text(encoding="utf-8"))
    evaluation = json.loads((ROOT / "results/step_30_5_evaluation_v4.json").read_text(encoding="utf-8"))
    tuned = json.loads((ROOT / "results/step_30_5_v4_tuned_result_audit.json").read_text(encoding="utf-8"))
    protocol = json.loads((ROOT / "results/step_30_5_training_protocol_v4.json").read_text(encoding="utf-8"))
    v3 = json.loads((ROOT / "results/step_30_5_training_v3.json").read_text(encoding="utf-8"))
    checks = 0

    def require(condition: bool, message: str) -> None:
        nonlocal checks
        checks += 1
        if not condition:
            raise AssertionError(message)

    require(manifest["schema"] == "step_30_5_manifest_v2", "schema")
    require(manifest["status"] == "complete_tuned_positive_pending_user_review", "status")
    require(manifest["step_30_4_user_confirmed"] is True, "30.4 confirmation")
    require(manifest["step_30_5_execution_complete"] is True, "execution")
    require(manifest["step_30_5_positive_gate_passed"] is True, "positive result")
    require(manifest["step_30_complete"] is False, "Step30 overclaim")
    require(manifest["scratch_sac_models_frozen"] == 5, "models")
    require(manifest["scratch_sac_learning_qualified_seeds"] == 5, "qualified count")
    require(manifest["lfd_initialized_sac_started"] is False, "30.6 premature")
    require(manifest["shared_sealed_conditions_executed"] is False, "sealed opened")
    require(manifest["full_isaac_policy_execution"] is False, "Isaac overclaim")
    require(manifest["controller_modified"] is False, "controller changed")
    require(manifest["video_created"] is False, "video created")
    require(manifest["next_stop"] == "user_review_before_step_30_6", "stop")
    require(training["accepted"] is True and training["status"] == "accepted", "training result")
    require(evaluation["passed"] is True and evaluation["passed_count"] == 39 and evaluation["check_count"] == 39, "evaluation result")
    require(tuned["passed"] is True and tuned["passed_count"] == 23, "tuned audit")
    require(v3["accepted"] is False and v3["status"] == "rejected", "v3 negative preserved")
    require(training["aggregate"]["selected_success_counts"] == [32, 31, 32, 32, 32], "success counts")
    require([row["steps_to_80_percent_development_success"] for row in training["members"]] == [20000, 20000, 30000, 20000, 20000], "steps80")
    require(training["aggregate"]["unsafe_event_count"] == 0, "unsafe")
    require(training["lfd_weights_loaded"] is False, "LfD loaded")
    require(training["sealed_conditions_executed"] is False, "training sealed")
    require(evaluation["sealed_conditions_executed"] is False, "evaluation sealed")
    require(sha256(ROOT / protocol["shared_sealed"]["path"]) == protocol["shared_sealed"]["sha256"], "sealed hash")
    marker_path = ROOT / "results/step_30_5_30_6_shared_sealed_open_marker.json"
    require(marker_path.is_file(), "30.6 sealed marker missing")
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    require(marker["status"] == "opened_once_rerun_forbidden", "30.6 sealed marker status")
    require(training["sealed_conditions_executed"] is False and evaluation["sealed_conditions_executed"] is False, "30.5 used sealed prematurely")
    records = [*manifest["documents"], *manifest["artifacts"], *manifest["sources"], *manifest["frozen_inputs"]]
    require(len({row["path"] for row in records}) == len(records), "duplicate record")
    for row in records:
        path = ROOT / row["path"]
        require(path.is_file(), f"missing {row['path']}")
        require(path.stat().st_size == row["bytes"], f"size {row['path']}")
        require(sha256(path) == row["sha256"], f"hash {row['path']}")
    expected_tokens = {
        "README.md": ["30.6将五个泛化LfD成员", "独立复现39/39"],
        "PROJECT_STATUS.md": ["30.5实现与结果", "v4五种子"],
        "PAPER_LOGIC.md": ["Step30.5建立项目内SAC", "共同sealed"],
        "RESEARCH_ROADMAP.md": ["30.6共同sealed已完成", "中位20k"],
        "steps/README.md": ["step_30_5_safe_residual_sac.py", "独立复现39/39"],
        "project_documents/README.md": ["Step30.5", "scratch 189/200"],
    }
    for relative, tokens in expected_tokens.items():
        text = (ROOT / relative).read_text(encoding="utf-8")
        for token in tokens:
            require(token in text, f"{relative} missing {token}")
    print(
        "STEP_30_5_CLOSEOUT_AUDIT: PASS "
        f"({checks} checks, {len(records)} hashes, tuned_positive=5/5, "
        "unsafe=0, sealed closed during Step30.5 and opened once in Step30.6)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
