#!/usr/bin/env python3
"""Verify every file frozen by the Step19.17-v9 result manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "results/step_19_17_v9_result_manifest.json"
OUTPUT = ROOT / "results/step_19_17_v9_result_manifest_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite v9 manifest audit")
    manifest = json.loads(MANIFEST.read_text())
    checks = []
    for row in manifest["files"]:
        path = ROOT / row["path"]
        checks.append({
            "path": row["path"],
            "exists": path.is_file(),
            "bytes_match": path.is_file() and path.stat().st_size == row["bytes"],
            "sha256_match": path.is_file() and sha256(path) == row["sha256"],
        })
    passed = (
        manifest["schema"] == "step_19_17_v9_result_manifest_v1"
        and len(checks) == len({row["path"] for row in checks})
        and all(row["exists"] and row["bytes_match"] and row["sha256_match"] for row in checks)
    )
    payload = {
        "schema": "step_19_17_v9_result_manifest_audit_v1",
        "date": "2026-08-26",
        "passed": passed,
        "verified_file_count": len(checks),
        "manifest_sha256": sha256(MANIFEST),
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V9_RESULT_MANIFEST_AUDIT: {'PASS' if passed else 'FAIL'} ({len(checks)} files)")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
