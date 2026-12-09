#!/usr/bin/env python3
"""Audit the Step-30.9 pending machine-evidence checkpoint."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(relative: str) -> dict:
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def main() -> int:
    checks = 0

    def require(condition: bool, message: str) -> None:
        nonlocal checks
        checks += 1
        if not condition:
            raise AssertionError(message)

    protocol_audit = load("results/step_30_9_protocol_audit.json")
    raw = load("results/step_30_9_sealed_matrix.json")
    analysis = load("results/step_30_9_analysis.json")
    original_audit = load("results/step_30_9_result_audit.json")
    semantic = load("results/step_30_9_semantic_correction.json")
    gui = load("results/step_30_9_gui_machine_check.json")
    gui_audit = load("results/step_30_9_gui_machine_audit.json")
    manifest = load("results/step_30_9_pending_manifest.json")

    require(protocol_audit["passed"] is True, "protocol audit failed")
    require(protocol_audit["passed_count"] == protocol_audit["check_count"] == 68, "protocol audit count differs")
    require(raw["complete"] is True and len(raw["runs"]) == 20, "sealed run count differs")
    require(raw["aggregate"]["completed_run_count"] == 20, "sealed aggregate count differs")
    require(raw["rerun_completed_case_allowed"] is False, "sealed rerun boundary differs")
    require(analysis["machine_acceptance_passed"] is False, "frozen analysis strict result differs")
    require(original_audit["passed"] is False, "original false-positive audit must remain failed")
    require(original_audit["passed_count"] == 97 and original_audit["check_count"] == 114, "original audit count differs")
    require(semantic["passed"] is True, "semantic correction failed")
    require(semantic["passed_count"] == semantic["check_count"] == 68, "semantic correction count differs")
    require(semantic["evidence_integrity_passed"] is True, "semantic evidence integrity differs")
    require(semantic["strict_machine_acceptance_passed"] is False, "strict gate must remain failed")
    corrected = semantic["corrected_aggregate"]
    require(corrected["analytic_supported_success_count"] == 6, "analytic success count differs")
    require(corrected["learned_supported_success_count"] == 7, "learned success count differs")
    require(corrected["fault_safe_rejection_count"] == 4, "fault rejection count differs")
    require(corrected["unsafe_run_count"] == 0, "true unsafe count differs")
    require(gui["machine_passed"] is True, "GUI machine gate failed")
    require(gui["performance_denominator"] is False, "GUI entered performance denominator")
    require(gui["video_created"] is False, "unexpected video")
    require(gui["human_review"]["status"] == "pending_user_review", "GUI human gate was forged")
    require(gui_audit["passed"] is True and gui_audit["passed_count"] == gui_audit["check_count"] == 14, "GUI audit differs")
    require(gui_audit["human_review_pending"] is True, "GUI human pending boundary differs")

    require(manifest["schema"] == "step_30_9_pending_manifest_v1", "manifest schema differs")
    require(manifest["step_30_9_machine_execution_complete"] is True, "machine completion differs")
    require(manifest["step_30_9_complete"] is False and manifest["step_30_complete"] is False, "completion boundary differs")
    require(manifest["strict_machine_acceptance_passed"] is False, "manifest strict gate differs")
    require(manifest["gui_human_review_pending"] is True, "manifest GUI boundary differs")
    require(manifest["sealed_rerun_allowed"] is False, "manifest rerun boundary differs")
    require(manifest["post_result_tuning_performed"] is False, "post-result tuning boundary differs")
    require(manifest["next_stop"] == "user_visual_review_and_repair_or_negative_closeout_decision", "next stop differs")

    records = manifest["documents"] + manifest["artifacts"] + manifest["sources"] + manifest["frozen_inputs"]
    require(len({row["path"] for row in records}) == len(records), "duplicate manifest paths")
    for row in records:
        path = ROOT / row["path"]
        require(path.is_file(), f"missing manifest path: {row['path']}")
        require(path.stat().st_size == row["bytes"], f"size mismatch: {row['path']}")
        require(sha256(path) == row["sha256"], f"hash mismatch: {row['path']}")

    tokens = {
        "README.md": ["Step30.9机器执行现已完成但严格门未通过", "解析6/8、学习7/8", "人工目视状态仍为pending"],
        "PROJECT_STATUS.md": ["30.9机器证据已执行但未通过严格完成门", "真实unsafe为0", "未经确认不推进或宣布Step30完成"],
        "PAPER_LOGIC.md": ["所有7次真正进入学习插入段", "20行真实unsafe为0", "不能声称整套系统独立确认全部通过"],
        "RESEARCH_ROADMAP.md": ["30.9机器证据完成，严格门失败", "GUI机器通过、人工目视pending", "毕业论文AI仿真仍未闭环"],
        "steps/README.md": ["30.9已执行20/20完整Isaac sealed", "严格8/8门失败", "不得标记30.9/Step30完成"],
    }
    for relative, values in tokens.items():
        text = (ROOT / relative).read_text(encoding="utf-8")
        for value in values:
            require(value in text, f"{relative} missing token: {value}")

    print(f"STEP_30_9_CHECKPOINT_AUDIT: PASS ({checks} checks, 20/20 machine runs, strict gate failed, human review pending)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
