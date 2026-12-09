#!/usr/bin/env python3
"""Audit v10 result/document synchronization without rewriting old manifests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_19_17_v10_project_sync_audit.json"
DOCUMENT_TOKENS = {
    "README.md": ["v10-R1", "192260–192262", "集成合同不可达", "step_19_17_v10_summary.md"],
    "PROJECT_STATUS.md": ["v10-R1", "0次自适应驱动更新", "15/15只读因果审计", "v1–v10-R1"],
    "PAPER_LOGIC.md": ["v10/R1", "候选0次降力", "固定50 N标签", "v1–v10-R1"],
    "RESEARCH_ROADMAP.md": ["负载转移时序重构方向门", "208.589–210.169 N", "v1–v10-R1"],
    "steps/README.md": ["Step19.17-v10", "0次降力/0次驱动更新", "step_19_17_v10_summary.md"],
    "STEP_30_LOG.md": ["Step19.17-v10", "192260–192262", "集成合同不可达", "不计Step30 AI贡献"],
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("refusing to overwrite v10 project-sync audit")
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    document_hashes = {}
    for relative, tokens in DOCUMENT_TOKENS.items():
        path = ROOT / relative
        text = path.read_text()
        check(f"document_exists:{relative}", path.is_file())
        check(f"document_date_current:{relative}", "最后更新：2026-08-26" in text)
        for token in tokens:
            check(f"document_token:{relative}:{token}", token in text)
        document_hashes[relative] = sha256(path)
    summary = (ROOT / "results/step_19_17_v10_summary.md").read_text()
    analysis = json.loads((ROOT / "results/step_19_17_v10r1_integration_analysis.json").read_text())
    matrix = json.loads((ROOT / "results/step_19_17_v10r1_adaptive_grip_probe_matrix.json").read_text())
    check("summary_has_infrastructure_invalid_boundary", "物理采样为0" in summary)
    check("summary_has_unreachable_boundary", "集成控制合同不可达" in summary)
    check("analysis_passed_15_of_15", analysis["passed"] and analysis["passed_count"] == 15)
    check("matrix_complete_interpretable", matrix["complete"] and matrix["interpretable"])
    check("matrix_not_candidate_eligible", not matrix["candidate_probe_eligible"])
    check("all_six_rows_safe", matrix["aggregate"]["safe_diagnostic_complete_count"] == 6)
    check("adaptive_never_executed", matrix["aggregate"]["adaptive_reduction_executed"] == 0)

    historical = json.loads((ROOT / "results/step_27_1_result_manifest.json").read_text())
    historical_readme_hash = historical["documentation_sync"]["README.md"]["sha256"]
    current_readme_hash = sha256(ROOT / "README.md")
    legacy_global_block = historical_readme_hash != current_readme_hash
    check("legacy_manifest_remains_unmodified", legacy_global_block)
    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_19_17_v10_project_sync_audit_v1",
        "date": "2026-08-26",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "documents": document_hashes,
        "legacy_global_audit": {
            "status": "known_historical_manifest_vs_living_document_hash_conflict",
            "observed_failure": "Step-27 manifest hash mismatch: README.md",
            "historical_readme_sha256": historical_readme_hash,
            "current_readme_sha256": current_readme_hash,
            "resolution_boundary": "Do not rewrite the frozen Step-27 manifest with current documents. The v10-specific sync audit hashes the current six documents instead.",
        },
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V10_PROJECT_SYNC_AUDIT: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

