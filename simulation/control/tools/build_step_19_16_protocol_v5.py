#!/usr/bin/env python3
"""Retain v4 heavy-slip negative and freeze Step-19.16 v5."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FAILURE = ROOT / "results/step_19_16_v4_heavy_slip_failure.json"
OUT = ROOT / "results/step_19_16_protocol_v5.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def item(relative: str) -> dict[str, object]:
    path = ROOT / relative
    return {"path": relative, "sha256": sha(path), "bytes": path.stat().st_size}


def main() -> int:
    if FAILURE.exists() or OUT.exists():
        raise FileExistsError("Refusing to overwrite Step-19.16 v5 freeze evidence")
    v4 = json.loads((ROOT / "results/step_19_16_development_v4.json").read_text(encoding="utf-8"))
    if not v4["complete"] or v4["accepted"] or sum(run["accepted"] for run in v4["runs"]) != 1:
        raise RuntimeError("Expected retained Step-19.16 v4 1/2 negative")
    heavy = v4["runs"][1]
    if "Battery slipped in gripper by 6.25 mm" not in heavy["result"]:
        raise RuntimeError("Unexpected v4 heavy failure")
    failure = {
        "schema": "step_19_16_v4_heavy_slip_failure_v1",
        "date": "2026-08-25",
        "status": "retained_complete_negative_1_of_2",
        "development": item("results/step_19_16_development_v4.json"),
        "frozen_v4_source": item(
            "results/development_archive/step_19_16_v4_visible_friction/"
            "frozen_step_19_16_visible_physical_friction_grasp_v4.py"
        ),
        "nominal_accepted": v4["runs"][0]["accepted"],
        "heavy_accepted": heavy["accepted"],
        "heavy_failure": heavy["result"],
        "heavy_contact_surfaces": heavy["contact_surfaces"],
        "diagnosis": (
            "The 40 N contact-establishment force met every local visible-gap and two-sided "
            "contact gate but was retained into new-pack lift, where the 0.50 kg, 0.85 friction "
            "case exceeded the 6.00 mm slip gate by 0.25 mm."
        ),
        "v5_change": "Increase the new pack from 40 N contact force to 80 N only when lift_new begins.",
    }
    FAILURE.write_text(json.dumps(failure, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pilot = json.loads((ROOT / "results/step_19_16_v5_new_transport_force_pilot.json").read_text(encoding="utf-8"))
    if not pilot["run"]["accepted"] or pilot["run"]["metrics"]["max_grasp_slip_mm"] >= 6.0:
        raise RuntimeError("v5 new-transport pilot did not pass")
    payload = {
        "schema": "step_19_16_visible_physical_friction_protocol_v5",
        "date": "2026-08-25",
        "status": "frozen_unexecuted",
        "classification": "physical_gripper_baseline_correction_not_machine_learning",
        "v4_failure": item("results/step_19_16_v4_heavy_slip_failure.json"),
        "v5_pilot": item("results/step_19_16_v5_new_transport_force_pilot.json"),
        "definition": item("results/step_19_16_definition.md"),
        "candidate": item("steps/step_19_16_visible_physical_friction_grasp.py"),
        "launcher": item("steps/step_19_16_current_system_check.py"),
        "frozen_parent": item("pick_place_ik.py"),
        "cases": [run["case"] for run in v4["runs"]],
        "contact_geometry_contract": {
            "surface": "finite_visible_collision_pad_inward_face_3x3_grid",
            "target": "finite_battery_collision_obb",
            "maximum_absolute_gap_mm": 0.20,
            "gate_relaxed_from_v2_v3_v4": False,
        },
        "force_schedule_n": {
            "initial_contact_close": 40.0,
            "old_guide_extraction": 235.0,
            "old_free_transport": 80.0,
            "new_free_transport": 80.0,
        },
        "common_controller_contract": {
            "step30_7_mode": "analytic",
            "learning_action_authority": False,
            "current_adopted_visual_and_safety_chain": True,
        },
        "machine_gates": {
            "completed_case_count": 2,
            "success_count": 2,
            "minimum_normal_force_each_pad_n": 5.0,
            "maximum_absolute_local_contact_gap_mm": 0.20,
            "maximum_grasp_slip_mm": 6.0,
            "all_six_forbidden_contacts_zero": True,
            "visible_surface_is_collision_prim": True,
            "imported_decorative_pad_hidden": True,
            "old_staged_force_log_count_each_case": 1,
            "new_transport_force_log_count_each_case": 1,
            "fixed_transport_joint_created_count": 0,
            "new_battery_seated": True,
        },
        "gui_gate": {"required_after_machine_pass": True, "human_review_required": True, "video_created": False},
        "outputs": {
            "raw_dir": "results/development_archive/step_19_16_v5_visible_friction",
            "development": "results/step_19_16_development_v5.json",
        },
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("STEP_19_16_PROTOCOL_V5_BUILD: PASS (v4 retained; new transport force frozen)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

