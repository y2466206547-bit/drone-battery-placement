#!/usr/bin/env python3
"""Build v2 manifest retaining the failed lexical-audit chain."""

from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import build_step_19_17_v10_result_manifest as base  # noqa: E402


OUTPUT = ROOT / "results/step_19_17_v10_result_manifest_v2.json"


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("refusing to overwrite v10 v2 result manifest")
    v1_path = ROOT / "results/step_19_17_v10_result_manifest.json"
    v1 = json.loads(v1_path.read_text())
    sync_v1 = json.loads((ROOT / "results/step_19_17_v10_project_sync_audit.json").read_text())
    sync_v2 = json.loads((ROOT / "results/step_19_17_v10_project_sync_audit_v2.json").read_text())
    file_paths = [record["path"] for record in v1["artifacts"] if record["kind"] == "file"]
    tree_paths = [record["path"] for record in v1["artifacts"] if record["kind"] == "tree"]
    file_paths += [
        "tools/audit_step_19_17_v10_project_sync_v2.py",
        "tools/build_step_19_17_v10_result_manifest_v2.py",
        "tools/audit_step_19_17_v10_result_manifest_v2.py",
        "results/step_19_17_v10_project_sync_audit_v2.json",
        "results/step_19_17_v10_result_manifest.json",
        "results/step_19_17_v10_result_manifest_audit.json",
    ]
    payload = {
        **{key: value for key, value in v1.items() if key not in {"schema", "status", "project_sync_passed", "artifacts"}},
        "schema": "step_19_17_v10_result_manifest_v2",
        "status": "complete_negative_integration_contract_unreachable",
        "project_sync_passed": sync_v2["passed"],
        "audit_correction": {
            "v1_passed_count": sync_v1["passed_count"],
            "v1_check_count": sync_v1["check_count"],
            "v1_failure_scope": "two overly strict contiguous documentation tokens",
            "v2_physical_or_controller_change": False,
            "v2_document_change": False,
        },
        "artifacts": [base.file_record(path) for path in file_paths] + [base.tree_record(path) for path in tree_paths],
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V10_RESULT_MANIFEST_V2: BUILT ({len(payload['artifacts'])} artifacts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

