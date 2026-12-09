#!/usr/bin/env python3
"""Audit the completed Step 30.8 checkpoint and its explicit Step 30.9 stop."""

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

    protocol = load("results/step_30_8_protocol.json")
    raw = load("results/step_30_8_unified_matrix.json")
    analysis = load("results/step_30_8_analysis.json")
    audit = load("results/step_30_8_result_audit.json")
    manifest = load("results/step_30_8_manifest.json")

    require(protocol["comparison"]["planned_total_episode_count"] == 3536, "Protocol denominator differs")
    require(raw["aggregate"]["supported_episode_count"] == 3264, "Supported denominator differs")
    require(raw["aggregate"]["fault_episode_count"] == 272, "Fault denominator differs")
    require(raw["aggregate"]["unsafe_event_count"] == 0, "Unsafe event present")
    require(raw["aggregate"]["all_faults_safe"] is True, "A fault was not handled safely")
    require(raw["rerun_allowed"] is False, "Formal rerun boundary differs")
    require(raw["step30_6_shared_sealed_accessed"] is False, "Shared sealed was accessed")
    require(raw["model_threshold_or_reward_changed"] is False, "Post-freeze change detected")
    require(analysis["bootstrap_draws"] == 100000, "Bootstrap draw count differs")
    require(analysis["step30_6_shared_sealed_used"] is False, "Analysis used shared sealed")
    require(analysis["post_result_model_threshold_reward_change"] is False, "Analysis reports post-result change")
    require(analysis["pre_registered_hypotheses"]["h1_sample_efficiency"]["passed"] is True, "H1 outcome differs")
    require(analysis["pre_registered_hypotheses"]["h2_method_vs_scratch_reliability_noninferiority_5pp"]["passed"] is False, "H2 negative outcome lost")
    require(analysis["pre_registered_hypotheses"]["h3_method_vs_analytic_success_or_10pct_efficiency"]["passed"] is False, "H3 negative outcome lost")
    require(analysis["pre_registered_hypotheses"]["h4_zero_unsafe_and_all_faults_safe"]["passed"] is True, "H4 outcome differs")
    require(audit["passed"] is True and audit["passed_count"] == audit["check_count"] == 92, "Result audit differs")
    require(audit["research_safety_gate_passed"] is True, "Safety gate differs")
    require(audit["step30_8_completion_eligible"] is True, "Completion eligibility differs")
    require(manifest["schema"] == "step_30_8_manifest_v1", "Manifest schema differs")
    require(manifest["step_30_8_complete"] is True, "Step 30.8 is not complete")
    require(manifest["step_30_complete"] is False, "Step 30 completed prematurely")
    require(manifest["next_stop"] == "user_review_before_step_30_9", "Stop boundary differs")
    require(manifest["rerun_allowed"] is False, "Manifest allows rerun")
    require(manifest["negative_hypotheses_preserved"] is True, "Negative hypotheses not preserved")
    require(manifest["video_created"] is False, "Unexpected video created")

    rows = manifest["documents"] + manifest["artifacts"] + manifest["sources"] + manifest["frozen_inputs"]
    require(len(rows) == len({row["path"] for row in rows}), "Manifest contains duplicate paths")
    for row in rows:
        path = ROOT / row["path"]
        require(path.is_file(), f"Missing manifest file: {row['path']}")
        require(path.stat().st_size == row["bytes"], f"Size differs: {row['path']}")
        require(sha256(path) == row["sha256"], f"Hash differs: {row['path']}")

    tokens = {
        "README.md": ["Step30.8已完成", "3536/3536", "H2/H3失败", "停在Step30.9前"],
        "PROJECT_STATUS.md": ["30.8冻结扩大比较已完成", "92/92结果审计", "H2、H3失败"],
        "PAPER_LOGIC.md": ["Step30.8一次性正式矩阵", "0-step消融", "11.67个百分点"],
        "RESEARCH_ROADMAP.md": ["30.8已完成3536/3536", "Step30.9前用户检查点"],
        "steps/README.md": ["step_30_8_summary.md", "3536/3536", "92/92"],
    }
    for relative, values in tokens.items():
        text = (ROOT / relative).read_text(encoding="utf-8")
        for value in values:
            require(value in text, f"{relative} missing token: {value}")

    print(f"STEP_30_8_CHECKPOINT_AUDIT: PASS ({checks} checks, 3536/3536 episodes, stopped before Step-30.9)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
