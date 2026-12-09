#!/usr/bin/env python3
"""Audit current-document synchronization for Step19.17-v10-R2."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_19_17_v10r2_project_sync_audit.json"
TOKENS = {
    "README.md": ["Step19.17-v10-R2", "候选仅2/3安全", "动态约210 N", "step_19_17_v10r2_summary.md"],
    "PROJECT_STATUS.md": ["v10-R2共同恢复15 mm", "19/19分析", "测量专用夹持力权限诊断", "v1–v10-R2"],
    "PAPER_LOGIC.md": ["v10-R2对两臂共同恢复15 mm", "负Y在35 N仍触发侧壁门", "不得写成自适应夹持已采用"],
    "RESEARCH_ROADMAP.md": ["夹持力观测语义方向门", "采样侧壁负担中位下降`33.31%`", "v1–v10-R2"],
    "steps/README.md": ["Step19.17-v10-R2", "最大滑移`1.134 mm`", "R2不晋级完整任务"],
    "STEP_30_LOG.md": ["Step19.17-v10-R2", "192270–192272", "19/19分析", "不计Step30 AI贡献"],
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("refusing to overwrite R2 sync audit")
    checks: list[dict[str, object]] = []
    hashes = {}

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    for relative, tokens in TOKENS.items():
        path = ROOT / relative
        text = path.read_text()
        check(f"date:{relative}", "最后更新：2026-08-26" in text)
        for token in tokens:
            check(f"token:{relative}:{token}", token in text)
        hashes[relative] = sha256(path)
    matrix = json.loads((ROOT / "results/step_19_17_v10r2_adaptive_grip_probe_matrix.json").read_text())
    analysis = json.loads((ROOT / "results/step_19_17_v10r2_adaptive_grip_probe_analysis.json").read_text())
    check("matrix_complete_interpretable_negative", matrix["complete"] and matrix["interpretable"] and matrix["status"] == "complete_negative")
    check("full_task_not_eligible", not matrix["candidate_probe_eligible"])
    check("analysis_19_of_19", analysis["passed"] and analysis["passed_count"] == 19)
    check("analysis_preserves_directional_signal", "directional_wall_load_signal" in analysis["classification"])
    check("analysis_preserves_invalid_proxy", "invalid_dynamic_normal_proxy" in analysis["classification"])
    check("summary_exists", (ROOT / "results/step_19_17_v10r2_summary.md").is_file())
    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_19_17_v10r2_project_sync_audit_v1",
        "date": "2026-08-26",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "document_hashes": hashes,
        "legacy_global_audit_boundary": "Frozen historical manifests hash earlier living-document versions; R2 uses this current-step document audit rather than rewriting prior manifests.",
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V10R2_PROJECT_SYNC_AUDIT: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

