#!/usr/bin/env python3
"""Audit Step-19.16 v2 before execution."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "results/step_19_16_protocol_v2.json"
O = ROOT / "results/step_19_16_protocol_v2_audit.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if O.exists():
        raise FileExistsError("Refusing to overwrite v2 audit")
    p = json.loads(P.read_text(encoding="utf-8"))
    rows: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        rows.append({"name": name, "passed": bool(passed)})

    check("schema", p["schema"].endswith("protocol_v2"))
    check("unexecuted", p["status"] == "frozen_unexecuted")
    for key in ("v1_failure", "definition", "physical_correction", "launcher", "frozen_parent"):
        row = p[key]
        path = ROOT / row["path"]
        check(f"{key}_exists", path.is_file())
        check(f"{key}_hash", sha(path) == row["sha256"])
    v1 = json.loads((ROOT / p["v1_failure"]["path"]).read_text(encoding="utf-8"))
    check("v1_retained", v1["status"] == "retained_precontact_negative")
    check("two_cases", len(p["cases"]) == 2)
    check("stress_case", p["cases"][1]["battery_mass_kg"] == 0.50 and p["cases"][1]["friction_scale"] == 0.85)
    control = p["common_controller_contract"]
    check("analytic_no_learning", control["step30_7_mode"] == "analytic" and control["learning_action_authority"] is False)
    check("old_visual_chain", control["wrist_old_visual_gate"] is True and control["wrist_old_bay_datum_correction"] is True)
    check("empty_bay_chain", control["wrist_empty_bay_route_observation"] is True and control["step28_8_quality_residual_preentry"] is True)
    gates = p["machine_gates"]
    check("two_success", gates["completed_case_count"] == gates["success_count"] == 2)
    check("contact_force", gates["minimum_normal_force_each_pad_n"] == 5.0)
    check("contact_gap", gates["maximum_absolute_contact_surface_gap_mm"] == 0.20)
    check("no_fixed_joint", gates["fixed_transport_joint_created_count"] == 0)
    check("visible_is_physical", gates["visible_surface_is_collision_prim"] is True)
    check("gui_human_gate", p["gui_gate"]["human_review_required"] is True)
    check("no_video", p["gui_gate"]["video_created"] is False)
    passed = all(bool(row["passed"]) for row in rows)
    out = {
        "schema": "step_19_16_protocol_v2_audit_v1",
        "date": "2026-08-25",
        "passed": passed,
        "passed_count": sum(bool(row["passed"]) for row in rows),
        "check_count": len(rows),
        "protocol_sha256": sha(P),
        "checks": rows
    }
    O.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_19_16_PROTOCOL_V2_AUDIT: {'PASS' if passed else 'FAIL'} ({out['passed_count']}/{out['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

