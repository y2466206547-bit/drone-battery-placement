#!/usr/bin/env python3
"""Audit Step31.7 status/claim synchronization across the six project documents."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "step_31_7_project_sync_audit.json"


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.7 project sync audit already exists")
    docs = {
        "README.md": (ROOT / "README.md").read_text(),
        "PROJECT_STATUS.md": (ROOT / "PROJECT_STATUS.md").read_text(),
        "PAPER_LOGIC.md": (ROOT / "PAPER_LOGIC.md").read_text(),
        "RESEARCH_ROADMAP.md": (ROOT / "RESEARCH_ROADMAP.md").read_text(),
        "steps/README.md": (ROOT / "steps/README.md").read_text(),
        "STEP_31_LOG.md": (ROOT / "STEP_31_LOG.md").read_text(),
    }
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    for name, text in docs.items():
        check(f"{name}_step31_7", "31.7" in text)
        check(f"{name}_complete", "论文证据包已完成" in text)
        check(f"{name}_user_gate", "用户论文内容检查门" in text)
        check(f"{name}_no_31_6", "31.6未执行" in text)
        check(f"{name}_no_q_claim", "Q-filter总体优势无证据" in text)
        check(f"{name}_demo_support", "demo critic/replay" in text)
        check(f"{name}_teacher_boundary", "教师可靠性非劣失败" in text)
        check(f"{name}_numbers", "943/960" in text and "959/960" in text and "14.33%" in text)
    readme = docs["README.md"]
    status = docs["PROJECT_STATUS.md"]
    logic = docs["PAPER_LOGIC.md"]
    road = docs["RESEARCH_ROADMAP.md"]
    step_index = docs["steps/README.md"]
    log = docs["STEP_31_LOG.md"]
    check("readme_outputs", "step_31_7_conference_paper_outline.md" in readme and "step_31_7_thesis_chapter_outline.md" in readme)
    check("status_priority", "毕业论文和毕业仍是最高优先级" in status)
    check("logic_title", "Demonstration-Replay Safe Residual Reinforcement Learning" in logic)
    check("logic_claim_matrix", "C31-1" in logic and "C31-6" in logic)
    check("road_next", "论文撰写、导师反馈" in road)
    check("step_index_tools", "build_step_31_7_paper_evidence.py" in step_index and "audit_step_31_7_result.py" in step_index)
    check("log_status", "| 31.7 |" in log and "已完成，待用户论文内容检查" in log)
    check("log_no_execution", "未执行训练、仿真、完整Isaac、GUI、视频或实机" in log)
    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_31_7_project_sync_audit_v1", "date": "2026-08-27",
        "passed": passed, "passed_count": sum(row["passed"] for row in checks), "check_count": len(checks),
        "checks": checks, "document_count": len(docs),
        "next_gate": "user_review_of_step31_7_paper_content_before_any_new_research_or_manuscript_expansion",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_31_7_PROJECT_SYNC_AUDIT: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
