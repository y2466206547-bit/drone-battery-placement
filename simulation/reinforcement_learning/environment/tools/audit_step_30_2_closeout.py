#!/usr/bin/env python3
"""Audit Step-30.2 hashes, status, documents and the user-review stop."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_digest(relative: str) -> dict[str, Any]:
    root = ROOT / relative
    files = sorted(path for path in root.rglob("*") if path.is_file())
    digest = hashlib.sha256()
    total_bytes = 0
    for path in files:
        name = path.relative_to(root).as_posix().encode("utf-8")
        data = path.read_bytes()
        digest.update(len(name).to_bytes(8, "big"))
        digest.update(name)
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
        total_bytes += len(data)
    return {
        "tree_sha256": digest.hexdigest(),
        "file_count": len(files),
        "total_bytes": total_bytes,
    }


def main() -> int:
    manifest = json.loads(
        (ROOT / "results/step_30_2_manifest.json").read_text(encoding="utf-8")
    )
    checks = 0

    def require(condition: bool, message: str) -> None:
        nonlocal checks
        checks += 1
        if not condition:
            raise AssertionError(message)

    require(manifest["schema"] == "step_30_2_manifest_v1", "schema")
    require(manifest["status"] == "complete_user_confirmed", "status")
    require(manifest["step_30_1_user_confirmed"] is True, "30.1 confirmation")
    require(manifest["step_30_2_complete"] is True, "30.2 incomplete")
    require(manifest["step_30_complete"] is False, "Step30 prematurely complete")
    require(manifest["new_demonstrations_collected"] is True, "data missing")
    require(manifest["lfd_training_started"] is False, "LfD prematurely trained")
    require(manifest["rl_training_started"] is False, "RL prematurely trained")
    require(manifest["controller_modified"] is False, "controller changed")
    require(manifest["video_created"] is False, "video unexpectedly created")
    require(manifest["step_30_2_user_review_confirmed"] is True, "30.2 review")
    require(manifest["next_stop"] == "step_30_3_authorized_and_completed", "wrong stop")

    expected_machine = {
        "isaac_calibration_success": "3_of_3",
        "tier_a_supported_success": "200_of_200",
        "fault_safe_handling": "16_of_16",
        "unique_decisions": 63778,
        "evaluation_checks": 111,
        "unsafe_events": 0,
    }
    require(manifest["machine_results"] == expected_machine, "machine summary")
    records = [
        *manifest["documents"], *manifest["artifacts"],
        *manifest["sources"], *manifest["frozen_inputs"],
    ]
    require(len(records) == 27, "record count")
    for record in records:
        path = ROOT / record["path"]
        require(path.is_file(), f"missing {record['path']}")
        require(path.stat().st_size == record["bytes"], f"size {record['path']}")
        require(sha256(path) == record["sha256"], f"hash {record['path']}")

    tree = manifest["full_isaac_raw_tree"]
    actual_tree = tree_digest(tree["tree_path"])
    require(actual_tree["tree_sha256"] == tree["tree_sha256"], "Isaac tree hash")
    require(actual_tree["file_count"] == tree["file_count"], "Isaac tree count")
    require(actual_tree["total_bytes"] == tree["total_bytes"], "Isaac tree bytes")

    expected_tokens = {
        "README.md": ["30.6将五个泛化LfD成员", "38/40"],
        "PROJECT_STATUS.md": ["30.3实现与结果", "30.5实现与结果"],
        "PAPER_LOGIC.md": ["Step30.3", "Step30.5建立项目内SAC"],
        "RESEARCH_ROADMAP.md": ["30.6共同sealed已完成", "LfD初始化安全残差RL"],
        "steps/README.md": ["step_30_2_protocol.json", "30.5后端源码"],
    }
    for relative, tokens in expected_tokens.items():
        text = (ROOT / relative).read_text(encoding="utf-8")
        for token in tokens:
            require(token in text, f"{relative} missing {token}")

    print(
        "STEP_30_2_CLOSEOUT_AUDIT: PASS "
        f"({checks} checks, {len(records)} files, {tree['file_count']} Isaac raw files, "
        "user_review_confirmed=True)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
