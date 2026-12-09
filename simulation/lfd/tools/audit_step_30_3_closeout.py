#!/usr/bin/env python3
"""Audit Step-30.3 offline LfD closeout without opening sealed data."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    manifest = json.loads(
        (ROOT / "results/step_30_3_manifest.json").read_text(encoding="utf-8")
    )
    protocol = json.loads(
        (ROOT / "results/step_30_3_training_protocol.json").read_text(encoding="utf-8")
    )
    training = json.loads(
        (ROOT / "results/step_30_3_training.json").read_text(encoding="utf-8")
    )
    evaluation = json.loads(
        (ROOT / "results/step_30_3_evaluation.json").read_text(encoding="utf-8")
    )
    checks = 0

    def require(condition: bool, message: str) -> None:
        nonlocal checks
        checks += 1
        if not condition:
            raise AssertionError(message)

    require(manifest["schema"] == "step_30_3_manifest_v1", "schema")
    require(manifest["status"] == "complete_user_confirmed", "status")
    require(manifest["step_30_2_user_confirmed"] is True, "30.2 confirmation")
    require(manifest["step_30_3_complete"] is True, "30.3 incomplete")
    require(manifest["step_30_3_user_confirmed"] is True, "30.3 confirmation")
    require(manifest["step_30_complete"] is False, "Step30 prematurely complete")
    require(manifest["five_member_lfd_trained"] is True, "models missing")
    require(manifest["sealed_lfd_test_npz_opened"] is False, "sealed opened")
    require(manifest["closed_loop_executed"] is False, "closed loop premature")
    require(manifest["full_isaac_policy_execution"] is False, "Isaac policy premature")
    require(manifest["rl_training_started"] is False, "RL premature")
    require(manifest["controller_modified"] is False, "controller changed")
    require(manifest["video_created"] is False, "video created")
    require(manifest["next_stop"] == "step_30_4_authorized_and_completed", "stop")
    require(training["sealed_lfd_test_npz_opened"] is False, "training opened sealed")
    require(evaluation["sealed_lfd_test_npz_opened"] is False, "evaluation opened sealed")
    require(evaluation["accepted"] is True and evaluation["check_count"] == 117, "evaluation")
    require(protocol["data"]["sealed_lfd_test_opened_for_training_or_selection"] is False, "protocol sealed")
    require(manifest["sealed_reference_unopened"]["content_read_or_rehashed_in_step_30_3"] is False, "sealed rehashed")

    records = [
        *manifest["documents"], *manifest["artifacts"], *manifest["sources"],
        *manifest["frozen_inputs_read_in_step_30_3"],
    ]
    require(len(records) == 31, "record count")
    sealed_path = protocol["data"]["sealed_lfd_test_path_frozen_but_forbidden_to_open"]
    require(all(row["path"] != sealed_path for row in records), "sealed in read records")
    for record in records:
        path = ROOT / record["path"]
        require(path.is_file(), f"missing {record['path']}")
        require(path.stat().st_size == record["bytes"], f"size {record['path']}")
        require(sha256(path) == record["sha256"], f"hash {record['path']}")

    expected = {
        "evaluation_checks": 117,
        "normalized_validation_mae": evaluation["metrics"]["normalized_mae"],
        "normalized_validation_p95_absolute_error": evaluation["metrics"]["normalized_p95_absolute_error"],
        "rare_validation_normalized_mae": evaluation["metrics"]["rare_normalized_mae"],
        "p95_normalized_ensemble_std": evaluation["metrics"]["p95_normalized_ensemble_std"],
    }
    require(manifest["machine_results"] == expected, "machine metrics")
    require(len({row["sha256"] for row in training["models"]}) == 5, "model hashes")

    expected_tokens = {
        "README.md": ["30.6将五个泛化LfD成员", "117/117"],
        "PROJECT_STATUS.md": ["30.3实现与结果", "30.5实现与结果"],
        "PAPER_LOGIC.md": ["Step30.3", "Step30.5建立项目内SAC"],
        "RESEARCH_ROADMAP.md": ["30.6共同sealed已完成", "中位20k"],
        "steps/README.md": ["step_30_3_training_protocol.json", "30.5后端源码"],
    }
    for relative, tokens in expected_tokens.items():
        text = (ROOT / relative).read_text(encoding="utf-8")
        for token in tokens:
            require(token in text, f"{relative} missing {token}")

    print(
        "STEP_30_3_CLOSEOUT_AUDIT: PASS "
        f"({checks} checks, {len(records)} hashes, 5 models, sealed unopened, "
        "next_stop=step_30_4_authorized_and_completed)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
