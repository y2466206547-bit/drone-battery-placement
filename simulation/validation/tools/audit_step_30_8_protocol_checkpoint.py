#!/usr/bin/env python3
"""Audit the synchronized Step 30.8 frozen-protocol stop point."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    manifest = json.loads((ROOT / "results/step_30_8_protocol_manifest.json").read_text(encoding="utf-8"))
    protocol = json.loads((ROOT / "results/step_30_8_protocol.json").read_text(encoding="utf-8"))
    audit = json.loads((ROOT / "results/step_30_8_protocol_audit.json").read_text(encoding="utf-8"))
    checks = 0

    def require(condition: bool, message: str) -> None:
        nonlocal checks
        checks += 1
        if not condition:
            raise AssertionError(message)

    require(manifest["schema"] == "step_30_8_protocol_manifest_v1", "schema")
    require(manifest["status"] == "protocol_frozen_unexecuted_pending_user_review", "status")
    require(manifest["step_30_8_protocol_complete"] is True, "protocol completion")
    require(manifest["step_30_8_execution_opened"] is False, "execution opened")
    require(manifest["step_30_8_complete"] is False and manifest["step_30_complete"] is False, "premature completion")
    require(manifest["next_stop"] == "user_review_before_step_30_8_matrix_execution", "stop")
    require(audit["accepted"] is True and audit["passed_count"] == audit["check_count"] == 3324, "protocol audit")
    require(protocol["comparison"]["planned_total_episode_count"] == 3536, "episode count")
    require(protocol["comparison"]["member_total"] == 17, "member count")
    require(protocol["data_isolation"]["step30_6_shared_sealed_used"] is False, "sealed isolation")
    require(manifest["video_created"] is False, "video")
    records = manifest["documents"] + manifest["artifacts"] + manifest["sources"] + manifest["frozen_inputs"]
    require(len({row["path"] for row in records}) == len(records), "duplicates")
    for row in records:
        path = ROOT / row["path"]
        require(path.is_file(), f"missing {row['path']}")
        require(path.stat().st_size == row["bytes"], f"size {row['path']}")
        require(sha256(path) == row["sha256"], f"hash {row['path']}")
    for relative in protocol["outputs"].values():
        require(not (ROOT / relative).exists(), f"formal output opened: {relative}")
    print(f"STEP_30_8_PROTOCOL_CHECKPOINT_AUDIT: PASS ({checks} checks, {len(records)} hashes, 3536 episodes unopened)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
