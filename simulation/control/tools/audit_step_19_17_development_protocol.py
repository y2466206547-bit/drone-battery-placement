#!/usr/bin/env python3
"""Pre-execution audit for Step19.17 development."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_19_17_development_protocol.json"
OUTPUT = ROOT / "results/step_19_17_development_protocol_audit.json"


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step19.17 audit")
    p = json.loads(PROTOCOL.read_text()); cases = p["cases"]; checks = []
    def ck(name: str, value: bool) -> None: checks.append({"name": name, "passed": bool(value)})
    candidate = [r for r in cases if r["physical_system"] == "step19_17_candidate_r2"]
    baseline = [r for r in cases if r["physical_system"] == "step19_16_current_r2"]
    ck("schema", p["schema"] == "step_19_17_development_protocol_v1")
    ck("counts", len(cases) == p["planned_run_count"] == 9 and len(candidate) == 6 and len(baseline) == 3)
    ck("unique_ids", len({r["case_id"] for r in cases}) == 9)
    ck("paired", all(sum(r["condition_id"] == b["condition_id"] for r in candidate) == 2 for b in baseline))
    ck("dual_candidate_arms", sum(r["arm"] == "analytic" for r in candidate) == 3 and sum(r["arm"] == "learned" for r in candidate) == 3)
    ck("fresh_namespace", {r["seed"] for r in cases} == {191700, 191701, 191702})
    ck("readonly_diagnosis", json.loads((ROOT / "results/step_19_17_readonly_failure_boundary.json").read_text())["passed"] is True)
    ck("no_learning_or_visual_change", "R2/RL/LfD unchanged" in p["scope"])
    for row in p["frozen_inputs"] + p["frozen_sources"]:
        path = ROOT / row["path"]
        ck(f"exists:{row['path']}", path.is_file())
        ck(f"size:{row['path']}", path.is_file() and path.stat().st_size == row["bytes"])
        ck(f"hash:{row['path']}", path.is_file() and sha256(path) == row["sha256"])
        if row["path"].endswith(".py"):
            try: ast.parse(path.read_text()); syntax = True
            except SyntaxError: syntax = False
            ck(f"syntax:{row['path']}", syntax)
    for rel in p["outputs"].values(): ck(f"absent:{rel}", not (ROOT / rel).exists())
    passed = all(x["passed"] for x in checks)
    result = {"schema": "step_19_17_development_protocol_audit_v1", "date": "2026-08-25", "passed": passed, "passed_count": sum(x["passed"] for x in checks), "check_count": len(checks), "protocol_sha256": sha256(PROTOCOL), "checks": checks}
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_PROTOCOL_AUDIT: {'PASS' if passed else 'FAIL'} ({result['passed_count']}/{result['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__": raise SystemExit(main())
