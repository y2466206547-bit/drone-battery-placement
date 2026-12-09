#!/usr/bin/env python3
"""Freeze corrected Step-19.16 v2 parent-controller launch contract."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/step_19_16_protocol_v2.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def item(relative: str) -> dict[str, object]:
    path = ROOT / relative
    return {"path": relative, "sha256": sha(path), "bytes": path.stat().st_size}


def main() -> int:
    if OUT.exists():
        raise FileExistsError("Refusing to overwrite frozen Step-19.16 v2 protocol")
    v1 = json.loads((ROOT / "results/step_19_16_v1_protocol_failure.json").read_text(encoding="utf-8"))
    if v1["status"] != "retained_precontact_negative":
        raise RuntimeError("Step-19.16 v1 negative evidence missing")
    payload = {
        "schema": "step_19_16_visible_physical_friction_protocol_v2",
        "date": "2026-08-25",
        "status": "frozen_unexecuted",
        "change_from_v1": "launch current adopted wrist-visual and guide-safety parent; physical correction unchanged",
        "v1_failure": item("results/step_19_16_v1_protocol_failure.json"),
        "definition": item("results/step_19_16_definition.md"),
        "physical_correction": item("steps/step_19_16_visible_physical_friction_grasp.py"),
        "launcher": item("steps/step_19_16_current_system_check.py"),
        "frozen_parent": item("pick_place_ik.py"),
        "cases": [
            {
                "case_id": "nominal_visible_friction",
                "battery_mass_kg": 0.366,
                "friction_scale": 1.0,
                "old_battery_xy_mm": [0.0, 0.0],
                "new_battery_xy_mm": [0.0, 0.0]
            },
            {
                "case_id": "heavy_lower_friction_visible_friction",
                "battery_mass_kg": 0.50,
                "friction_scale": 0.85,
                "old_battery_xy_mm": [0.0, 0.35],
                "new_battery_xy_mm": [0.0, -0.35]
            }
        ],
        "common_controller_contract": {
            "step30_7_mode": "analytic",
            "wrist_old_visual_gate": True,
            "wrist_old_bay_datum_correction": True,
            "wrist_empty_bay_route_observation": True,
            "step28_safe_bay_datum_arbitration": True,
            "step28_6_late_view_preentry_fusion": True,
            "step28_8_quality_residual_preentry": True,
            "learning_action_authority": False
        },
        "machine_gates": {
            "completed_case_count": 2,
            "success_count": 2,
            "minimum_normal_force_each_pad_n": 5.0,
            "maximum_absolute_contact_surface_gap_mm": 0.20,
            "maximum_grasp_slip_mm": 6.0,
            "all_six_forbidden_contacts_zero": True,
            "visible_surface_is_collision_prim": True,
            "imported_decorative_pad_hidden": True,
            "fixed_transport_joint_created_count": 0,
            "new_battery_seated": True
        },
        "gui_gate": {
            "required_after_machine_pass": True,
            "performance_denominator": False,
            "video_created": False,
            "human_review_required": True
        },
        "outputs": {
            "raw_dir": "results/development_archive/step_19_16_v2_visible_friction",
            "development": "results/step_19_16_development_v2.json"
        }
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("STEP_19_16_PROTOCOL_V2_BUILD: PASS (v1 retained, current safe parent frozen)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
