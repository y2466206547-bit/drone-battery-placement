#!/usr/bin/env python3
"""Audit machine evidence for Step 30.9 GUI check without claiming human acceptance."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "results/step_30_9_protocol.json"
M = ROOT / "results/step_30_9_gui_execution_marker.json"
G = ROOT / "results/step_30_9_gui_machine_check.json"
O = ROOT / "results/step_30_9_gui_machine_audit.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if O.exists():
        raise FileExistsError("Refusing to overwrite Step-30.9 GUI audit")
    p = json.loads(P.read_text()); g = json.loads(G.read_text()); checks = []
    def check(name, value): checks.append({"name": name, "passed": bool(value)})
    check("schema", g["schema"] == "step_30_9_gui_machine_check_v1")
    check("protocol_hash", g["protocol_sha256"] == sha(P))
    check("marker_hash", g["marker_sha256"] == sha(M))
    check("machine_gate_consistency", g["machine_passed"] == all(g["machine_gates"].values()))
    check("not_performance_denominator", g["performance_denominator"] is False)
    check("no_video", g["video_created"] is False)
    check("human_pending_not_forged", g["human_review"]["status"] == "pending_user_review")
    check("visual_files", g["camera_png_count"] > 0 and g["runtime_overlay_count"] > 0)
    for relative in g["representative_visual_files"]:
        check(f"visual:{relative}", (ROOT / relative).is_file())
    passed = all(x["passed"] for x in checks)
    out = {
        "schema": "step_30_9_gui_machine_audit_v1", "date": "2026-08-24",
        "passed": passed, "passed_count": sum(x["passed"] for x in checks), "check_count": len(checks),
        "machine_passed": g["machine_passed"], "human_review_pending": True,
        "gui_sha256": sha(G), "checks": checks,
    }
    O.write_text(json.dumps(out, indent=2) + "\n")
    print(f"STEP_30_9_GUI_AUDIT: {'PASS' if passed else 'FAIL'} ({out['passed_count']}/{out['check_count']}, human review pending)")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
