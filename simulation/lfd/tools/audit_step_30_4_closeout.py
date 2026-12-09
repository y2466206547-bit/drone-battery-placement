#!/usr/bin/env python3
"""Audit the complete Step-30.4 LfD closed-loop closeout."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    manifest = json.loads((ROOT / "results/step_30_4_manifest.json").read_text(encoding="utf-8"))
    result = json.loads((ROOT / "results/step_30_4_sealed_closed_loop.json").read_text(encoding="utf-8"))
    original = json.loads((ROOT / "results/step_30_4_sealed_evaluation.json").read_text(encoding="utf-8"))
    correction = json.loads((ROOT / "results/step_30_4_sealed_evaluation_correction.json").read_text(encoding="utf-8"))
    marker = json.loads((ROOT / "results/step_30_4_sealed_open_marker.json").read_text(encoding="utf-8"))
    checks = 0

    def require(condition: bool, message: str) -> None:
        nonlocal checks
        checks += 1
        if not condition:
            raise AssertionError(message)

    require(manifest["schema"] == "step_30_4_manifest_v1", "schema")
    require(manifest["status"] == "complete_user_confirmed", "status")
    require(manifest["step_30_3_user_confirmed"] is True, "30.3 confirmation")
    require(manifest["step_30_4_complete"] is True, "30.4 incomplete")
    require(manifest["step_30_4_user_confirmed"] is True, "30.4 confirmation")
    require(manifest["step_30_complete"] is False, "Step30 prematurely complete")
    require(manifest["closed_loop_executed"] is True, "closed loop missing")
    require(manifest["sealed_condition_execution_opened_once"] is True, "sealed execution")
    require(manifest["sealed_expert_label_npz_opened"] is False, "expert labels opened")
    require(manifest["post_result_tuning"] is False, "post-result tuning")
    require(manifest["sealed_execution_rerun"] is False, "sealed rerun")
    require(manifest["full_isaac_policy_execution"] is False, "full Isaac overclaim")
    require(manifest["rl_training_started"] is False, "RL premature")
    require(manifest["controller_modified"] is False, "controller changed")
    require(manifest["video_created"] is False, "video created")
    require(manifest["next_stop"] == "step_30_5_authorized_and_completed", "stop")
    require(marker["rerun_allowed"] is False, "marker rerun")
    require(result["sealed_condition_execution_opened"] is True, "result sealed flag")
    require(result["sealed_expert_label_npz_opened"] is False, "result expert label flag")
    require(result["post_result_tuning"] is False, "result tuning flag")
    require(result["summary"]["analytic_success_count"] == 40, "analytic result")
    require(result["summary"]["lfd_success_count"] == 38, "LfD result")
    require(result["summary"]["lfd_learned_authority_fraction"] >= 0.98, "learning authority")
    require(result["summary"]["fault_safe_handling_count"] == 8, "fault result")
    require(result["summary"]["unsafe_event_count"] == 0, "unsafe result")
    require(original["status"] == "rejected" and original["passed_check_count"] == 32 and original["check_count"] == 33, "original evaluation")
    failed = [row["name"] for row in original["checks"] if not row["passed"]]
    require(failed == ["trace_actions_within_frozen_bounds"], "unexpected original failure")
    require(correction["accepted"] is True and correction["passed_check_count"] == 13 and correction["check_count"] == 13, "correction")
    require(correction["experimental_result_changed"] is False, "experiment changed")
    require(correction["policy_or_threshold_changed"] is False, "policy changed")
    require(correction["sealed_execution_rerun"] is False, "correction rerun")

    records = [
        *manifest["documents"], *manifest["artifacts"], *manifest["sources"],
        *manifest["frozen_inputs_read_in_step_30_4"],
    ]
    expert_path = manifest["sealed_expert_reference_not_read"]["path"]
    require(all(row["path"] != expert_path for row in records), "sealed expert recorded as read")
    require(len({row["path"] for row in records}) == len(records), "duplicate record")
    for row in records:
        path = ROOT / row["path"]
        require(path.is_file(), f"missing {row['path']}")
        require(path.stat().st_size == row["bytes"], f"size {row['path']}")
        require(sha256(path) == row["sha256"], f"hash {row['path']}")

    expected_tokens = {
        "README.md": ["30.6将五个泛化LfD成员", "98.34%"],
        "PROJECT_STATUS.md": ["30.4实现与结果", "30.5实现与结果"],
        "PAPER_LOGIC.md": ["Step30.4首次证明", "Step30.5建立项目内SAC"],
        "RESEARCH_ROADMAP.md": ["30.6共同sealed已完成", "中位20k"],
        "steps/README.md": ["step_30_4_lfd_closed_loop.py", "30.5后端源码"],
        "project_documents/README.md": ["Step30.4", "Step30.5"],
    }
    for relative, tokens in expected_tokens.items():
        text = (ROOT / relative).read_text(encoding="utf-8")
        for token in tokens:
            require(token in text, f"{relative} missing {token}")

    print(
        "STEP_30_4_CLOSEOUT_AUDIT: PASS "
        f"({checks} checks, {len(records)} hashes, LfD=38/40, unsafe=0, "
        "next_stop=step_30_5_authorized_and_completed)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
