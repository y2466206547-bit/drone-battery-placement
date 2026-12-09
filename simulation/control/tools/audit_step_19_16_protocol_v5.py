#!/usr/bin/env python3
"""Audit the frozen Step-19.16 v5 protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "results/step_19_16_protocol_v5.json"
O = ROOT / "results/step_19_16_protocol_v5_audit.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if O.exists():
        raise FileExistsError("Refusing to overwrite Step-19.16 v5 audit")
    p = json.loads(P.read_text(encoding="utf-8"))
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("schema", p["schema"].endswith("protocol_v5"))
    check("unexecuted", p["status"] == "frozen_unexecuted")
    for key in ("v4_failure", "v5_pilot", "definition", "candidate", "launcher", "frozen_parent"):
        row = p[key]
        path = ROOT / row["path"]
        check(f"{key}_exists", path.is_file())
        check(f"{key}_hash", path.is_file() and sha(path) == row["sha256"])
    failure = json.loads((ROOT / p["v4_failure"]["path"]).read_text(encoding="utf-8"))
    check("v4_retained", failure["status"] == "retained_complete_negative_1_of_2")
    check("v4_nominal_only", failure["nominal_accepted"] is True and failure["heavy_accepted"] is False)
    pilot = json.loads((ROOT / p["v5_pilot"]["path"]).read_text(encoding="utf-8"))
    check("heavy_pilot_pass", pilot["run"]["accepted"] is True)
    check("two_cases", len(p["cases"]) == 2)
    check("stress_case", p["cases"][1]["battery_mass_kg"] == 0.50 and p["cases"][1]["friction_scale"] == 0.85)
    geometry = p["contact_geometry_contract"]
    check("finite_pad", geometry["surface"].startswith("finite_visible_collision_pad"))
    check("gap_not_relaxed", geometry["maximum_absolute_gap_mm"] == 0.20 and geometry["gate_relaxed_from_v2_v3_v4"] is False)
    check("force_schedule", p["force_schedule_n"] == {"initial_contact_close": 40.0, "old_guide_extraction": 235.0, "old_free_transport": 80.0, "new_free_transport": 80.0})
    check("analytic_no_learning", p["common_controller_contract"]["learning_action_authority"] is False)
    check("no_fixed_joint", p["machine_gates"]["fixed_transport_joint_created_count"] == 0)
    check("gui_human_gate", p["gui_gate"]["human_review_required"] is True)
    check("no_video", p["gui_gate"]["video_created"] is False)
    passed = all(bool(row["passed"]) for row in checks)
    out = {
        "schema": "step_19_16_protocol_v5_audit_v1",
        "date": "2026-08-25",
        "passed": passed,
        "passed_count": sum(bool(row["passed"]) for row in checks),
        "check_count": len(checks),
        "protocol_sha256": sha(P),
        "checks": checks,
    }
    O.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_19_16_PROTOCOL_V5_AUDIT: {'PASS' if passed else 'FAIL'} ({out['passed_count']}/{out['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

