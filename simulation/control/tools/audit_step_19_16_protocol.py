#!/usr/bin/env python3
"""Audit the frozen Step-19.16 protocol before Isaac execution."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "results/step_19_16_protocol.json"
O = ROOT / "results/step_19_16_protocol_audit.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if O.exists():
        raise FileExistsError("Refusing to overwrite Step-19.16 protocol audit")
    p = json.loads(P.read_text(encoding="utf-8"))
    checks: list[dict[str, object]] = []

    def check(name: str, value: bool) -> None:
        checks.append({"name": name, "passed": bool(value)})

    check("schema", p["schema"] == "step_19_16_visible_physical_friction_protocol_v1")
    check("unexecuted", p["status"] == "frozen_unexecuted")
    check("not_ml", p["classification"].endswith("not_machine_learning"))
    check("two_cases", len(p["cases"]) == 2)
    check("unique_cases", len({x["case_id"] for x in p["cases"]}) == 2)
    check("nominal_case", p["cases"][0]["friction_scale"] == 1.0)
    check("stress_case", p["cases"][1]["battery_mass_kg"] == 0.50 and p["cases"][1]["friction_scale"] == 0.85)
    check("definition_hash", p["definition"]["sha256"] == sha(ROOT / p["definition"]["path"]))
    check("candidate_hash", p["candidate"]["sha256"] == sha(ROOT / p["candidate"]["path"]))
    check("parent_hash", p["frozen_parent"]["sha256"] == sha(ROOT / p["frozen_parent"]["path"]))
    gates = p["machine_gates"]
    check("two_successes", gates["completed_case_count"] == gates["success_count"] == 2)
    check("two_sided_force", gates["minimum_normal_force_each_pad_n"] == 5.0)
    check("contact_gap", gates["maximum_absolute_contact_surface_gap_mm"] == 0.20)
    check("slip", gates["maximum_grasp_slip_mm"] == 6.0)
    check("zero_forbidden", gates["forbidden_contact_force_n"] == 0.0)
    check("same_visible_physical_prim", gates["visible_surface_is_collision_prim"] is True)
    check("decorative_pad_hidden", gates["imported_decorative_pad_hidden"] is True)
    check("no_fixed_joint", gates["fixed_transport_joint_created_count"] == 0)
    check("no_attachment", gates["surface_gripper_or_attachment_allowed"] is False)
    check("gui_required", p["gui_gate"]["human_review_required"] is True)
    check("gui_not_performance", p["gui_gate"]["performance_denominator"] is False)
    check("no_video", p["gui_gate"]["video_created"] is False)
    learning = p["learning_boundary"]
    check("no_model_change", learning["model_change_allowed"] is False)
    check("no_training", learning["training_allowed"] is False)
    check("no_reward_change", learning["reward_or_learning_gate_change_allowed"] is False)
    check("not_step30_result", learning["counts_as_step30_machine_learning_result"] is False)
    passed = all(bool(row["passed"]) for row in checks)
    out = {
        "schema": "step_19_16_protocol_audit_v1",
        "date": "2026-08-25",
        "passed": passed,
        "passed_count": sum(bool(row["passed"]) for row in checks),
        "check_count": len(checks),
        "protocol_sha256": sha(P),
        "checks": checks,
    }
    O.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_19_16_PROTOCOL_AUDIT: {'PASS' if passed else 'FAIL'} ({out['passed_count']}/{out['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

