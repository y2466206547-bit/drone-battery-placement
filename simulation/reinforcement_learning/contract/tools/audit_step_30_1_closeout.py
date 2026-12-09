#!/usr/bin/env python3
"""Audit the synchronized Step-30.1 closeout and user-review stop."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    manifest_path = ROOT / "results/step_30_1_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checks = 0

    def require(condition: bool, message: str) -> None:
        nonlocal checks
        checks += 1
        if not condition:
            raise AssertionError(message)

    require(manifest["schema"] == "step_30_1_manifest_v1", "manifest schema")
    require(manifest["status"] == "complete_user_confirmed", "manifest status")
    require(manifest["step_30_started"] is True, "Step 30 not started")
    require(manifest["step_30_1_complete"] is True, "Step 30.1 incomplete")
    require(manifest["step_30_complete"] is False, "Step 30 prematurely complete")
    require(manifest["training_started"] is False, "training prematurely started")
    require(manifest["new_demonstrations_collected"] is False, "data prematurely opened")
    require(manifest["controller_modified"] is False, "controller unexpectedly modified")
    require(manifest["video_created"] is False, "video unexpectedly created")
    require(manifest["user_review_confirmed"] is True, "user review not confirmed")
    require(manifest["next_stop"] == "step_30_2_authorized_and_completed", "wrong next stop")
    require(manifest["contract_evaluation_accepted"] is True, "contract rejected")
    require(manifest["contract_evaluation_check_count"] == 66, "contract check count")
    require(manifest["environment_audit_accepted"] is True, "environment rejected")

    records: list[tuple[str, str]] = []

    def collect(value: Any) -> None:
        if isinstance(value, dict):
            if isinstance(value.get("path"), str) and isinstance(value.get("sha256"), str):
                records.append((value["path"], value["sha256"]))
            for nested in value.values():
                collect(nested)
        elif isinstance(value, list):
            for nested in value:
                collect(nested)

    collect(manifest)
    require(len(records) == 19, "unexpected manifest record count")
    for relative, expected in records:
        path = ROOT / relative
        require(path.is_file(), f"missing manifest path: {relative}")
        require(sha256(path) == expected, f"hash mismatch: {relative}")

    expected_tokens = {
        "README.md": ["30.6将五个泛化LfD成员", "0.004948"],
        "PROJECT_STATUS.md": ["步骤 30：毕业论文AI核心仿真总步骤", "117/117"],
        "PAPER_LOGIC.md": ["Step30.1已冻结机器可读合同", "Step30.3"],
        "RESEARCH_ROADMAP.md": ["30.6共同sealed已完成", "中位20k"],
        "steps/README.md": ["step_30_1_ai_simulation_contract.json", "30.5后端源码"],
    }
    for relative, tokens in expected_tokens.items():
        text = (ROOT / relative).read_text(encoding="utf-8")
        for token in tokens:
            require(token in text, f"{relative} missing token: {token}")

    print(
        "STEP_30_1_CLOSEOUT_AUDIT: PASS "
        f"({checks} checks, {len(records)} hashes, training_started=False, "
        "user_review_confirmed=True)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
