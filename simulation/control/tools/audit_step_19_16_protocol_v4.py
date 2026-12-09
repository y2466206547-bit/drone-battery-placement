#!/usr/bin/env python3
"""Audit the frozen Step-19.16 v4 protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "results/step_19_16_protocol_v4.json"
O = ROOT / "results/step_19_16_protocol_v4_audit.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if O.exists():
        raise FileExistsError("Refusing to overwrite Step-19.16 v4 audit")
    p = json.loads(P.read_text(encoding="utf-8"))
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("schema", p["schema"].endswith("protocol_v4"))
    check("unexecuted", p["status"] == "frozen_unexecuted")
    for key in ("v3_failure", "pilot_ledger", "definition", "candidate", "launcher", "frozen_parent"):
        row = p[key]
        path = ROOT / row["path"]
        check(f"{key}_exists", path.is_file())
        check(f"{key}_hash", path.is_file() and sha(path) == row["sha256"])
    v3 = json.loads((ROOT / p["v3_failure"]["path"]).read_text(encoding="utf-8"))
    check("v3_retained", v3["status"] == "retained_complete_negative")
    check("v3_gap_only", v3["failed_gates"] == ["contact_surface_gap"])
    check("gap_not_relaxed", v3["gap_gate_relaxed"] is False)
    ledger = json.loads((ROOT / p["pilot_ledger"]["path"]).read_text(encoding="utf-8"))
    check("three_pilots_retained", len(ledger["pilots"]) == 3)
    check("pilot_not_formal", ledger["formal_performance_evidence"] is False)
    check("two_cases", len(p["cases"]) == 2)
    check("stress_case", p["cases"][1]["battery_mass_kg"] == 0.50 and p["cases"][1]["friction_scale"] == 0.85)
    geometry = p["contact_geometry_contract"]
    check("finite_pad", geometry["surface"] == "finite_visible_collision_pad_inward_face_3x3_grid")
    check("local_gap_unchanged", geometry["maximum_absolute_gap_mm"] == 0.20 and geometry["gate_relaxed_from_v2_v3"] is False)
    check("staged_force", p["force_schedule_n"] == {"initial_contact_close": 40.0, "old_guide_extraction": 235.0, "old_free_transport": 80.0})
    check("analytic_no_learning", p["common_controller_contract"]["learning_action_authority"] is False)
    gates = p["machine_gates"]
    check("two_success", gates["completed_case_count"] == gates["success_count"] == 2)
    check("no_fixed_joint", gates["fixed_transport_joint_created_count"] == 0)
    check("visible_is_physical", gates["visible_surface_is_collision_prim"] is True)
    check("gui_human_gate", p["gui_gate"]["human_review_required"] is True)
    check("no_video", p["gui_gate"]["video_created"] is False)
    passed = all(bool(row["passed"]) for row in checks)
    out = {
        "schema": "step_19_16_protocol_v4_audit_v1",
        "date": "2026-08-25",
        "passed": passed,
        "passed_count": sum(bool(row["passed"]) for row in checks),
        "check_count": len(checks),
        "protocol_sha256": sha(P),
        "checks": checks,
    }
    O.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_19_16_PROTOCOL_V4_AUDIT: {'PASS' if passed else 'FAIL'} ({out['passed_count']}/{out['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

