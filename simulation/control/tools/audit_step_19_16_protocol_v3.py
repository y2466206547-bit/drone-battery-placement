#!/usr/bin/env python3
"""Audit the frozen Step-19.16 v3 protocol before Isaac execution."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "results/step_19_16_protocol_v3.json"
O = ROOT / "results/step_19_16_protocol_v3_audit.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if O.exists():
        raise FileExistsError("Refusing to overwrite Step-19.16 v3 audit")
    p = json.loads(P.read_text(encoding="utf-8"))
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("schema", p["schema"].endswith("protocol_v3"))
    check("unexecuted", p["status"] == "frozen_unexecuted")
    for key in ("v2_failure", "definition", "physical_correction_and_measurement", "launcher", "frozen_parent"):
        row = p[key]
        path = ROOT / row["path"]
        check(f"{key}_exists", path.is_file())
        check(f"{key}_hash", path.is_file() and sha(path) == row["sha256"])
    v2 = json.loads((ROOT / p["v2_failure"]["path"]).read_text(encoding="utf-8"))
    check("v2_retained_negative", v2["status"] == "retained_complete_negative")
    check("v2_only_gap_failed", v2["failed_gates"] == ["contact_surface_gap"])
    check("v2_no_gate_relaxation", v2["gate_relaxed"] is False)
    check("two_cases", len(p["cases"]) == 2)
    check("stress_case", p["cases"][1]["battery_mass_kg"] == 0.50 and p["cases"][1]["friction_scale"] == 0.85)
    measurement = p["measurement_contract"]
    check("real_face_normal", measurement["surface"] == "each visible collision pad local-Y face")
    check("gap_gate_unchanged", measurement["maximum_absolute_gap_mm"] == 0.20 and measurement["gate_relaxed_from_v2"] is False)
    control = p["common_controller_contract"]
    check("analytic_no_learning", control["step30_7_mode"] == "analytic" and control["learning_action_authority"] is False)
    gates = p["machine_gates"]
    check("two_success", gates["completed_case_count"] == gates["success_count"] == 2)
    check("contact_force", gates["minimum_normal_force_each_pad_n"] == 5.0)
    check("no_fixed_joint", gates["fixed_transport_joint_created_count"] == 0)
    check("visible_is_physical", gates["visible_surface_is_collision_prim"] is True)
    check("gui_human_gate", p["gui_gate"]["human_review_required"] is True)
    check("no_video", p["gui_gate"]["video_created"] is False)
    passed = all(bool(row["passed"]) for row in checks)
    out = {
        "schema": "step_19_16_protocol_v3_audit_v1",
        "date": "2026-08-25",
        "passed": passed,
        "passed_count": sum(bool(row["passed"]) for row in checks),
        "check_count": len(checks),
        "protocol_sha256": sha(P),
        "checks": checks,
    }
    O.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_19_16_PROTOCOL_V3_AUDIT: {'PASS' if passed else 'FAIL'} ({out['passed_count']}/{out['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

