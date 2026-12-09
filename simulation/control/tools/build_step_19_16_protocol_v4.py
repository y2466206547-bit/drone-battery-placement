#!/usr/bin/env python3
"""Retain v3/pilot negatives and freeze the staged-force finite-pad v4."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
V3_FAILURE = ROOT / "results/step_19_16_v3_contact_geometry_failure.json"
PILOT_LEDGER = ROOT / "results/step_19_16_v4_force_pilot_ledger.json"
OUT = ROOT / "results/step_19_16_protocol_v4.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def item(relative: str) -> dict[str, object]:
    path = ROOT / relative
    return {"path": relative, "sha256": sha(path), "bytes": path.stat().st_size}


def main() -> int:
    if PILOT_LEDGER.exists() or OUT.exists():
        raise FileExistsError("Refusing to overwrite Step-19.16 v4 freeze evidence")
    v3_path = ROOT / "results/step_19_16_development_v3.json"
    v3 = json.loads(v3_path.read_text(encoding="utf-8"))
    if not v3["complete"] or v3["accepted"]:
        raise RuntimeError("Expected a complete v3 negative")
    failed = sorted({name for run in v3["runs"] for name, passed in run["gates"].items() if not passed})
    if failed != ["contact_surface_gap"]:
        raise RuntimeError(f"Unexpected v3 failed gates: {failed}")
    v3_failure = {
        "schema": "step_19_16_v3_contact_geometry_failure_v1",
        "date": "2026-08-25",
        "status": "retained_complete_negative",
        "development": item("results/step_19_16_development_v3.json"),
        "frozen_v3_source": item(
            "results/development_archive/step_19_16_v3_visible_friction/"
            "frozen_step_19_16_visible_physical_friction_grasp_v3.py"
        ),
        "physical_task_success_count": sum(run["result"] == "SUCCESS" for run in v3["runs"]),
        "accepted_count": sum(bool(run["accepted"]) for run in v3["runs"]),
        "failed_gates": failed,
        "diagnosis": (
            "v3 corrected the pad-centre axis but still treated each finite 20 mm pad face as "
            "an infinite plane and projected the full 165.6 mm battery OBB onto it. A small "
            "yaw therefore attributed a remote battery corner, outside the pad footprint, to "
            "the local contact gap."
        ),
        "v4_measurement_change": (
            "Cast a 3x3 grid of rays from each finite rendered inward pad face into the finite "
            "battery OBB and gate the worst local signed entry distance at the actual footprint."
        ),
        "gap_gate_relaxed": False,
    }
    if V3_FAILURE.exists():
        retained = json.loads(V3_FAILURE.read_text(encoding="utf-8"))
        if retained != v3_failure:
            raise RuntimeError("Existing v3 failure evidence differs from the deterministic build")
    else:
        V3_FAILURE.write_text(json.dumps(v3_failure, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    pilot_paths = [
        "results/step_19_16_v4_force_pilot_40n.json",
        "results/step_19_16_v4_force_pilot_80n.json",
        "results/step_19_16_v4_staged_force_pilot.json",
    ]
    pilots = [json.loads((ROOT / path).read_text(encoding="utf-8")) for path in pilot_paths]
    pilot_results = [pilot["run"]["result"] for pilot in pilots]
    if not (
        pilot_results[0].startswith("FAILED - ")
        and pilot_results[1].startswith("FAILED - ")
        and pilot_results[2] == "SUCCESS"
    ):
        raise RuntimeError("Unexpected Step-19.16 force pilot history")
    ledger = {
        "schema": "step_19_16_v4_force_pilot_ledger_v1",
        "date": "2026-08-25",
        "formal_performance_evidence": False,
        "pilots": [item(path) for path in pilot_paths],
        "decision": {
            "contact_close_force_n": 40.0,
            "guide_extraction_force_n": 235.0,
            "free_transport_force_n": 80.0,
            "reason": (
                "40 N and 80 N continuous-force pilots produced clean local compression but "
                "failed the sustained guide-contact safety gate. The staged pilot completed "
                "the full task without attachment; retain the staged force schedule."
            ),
        },
    }
    PILOT_LEDGER.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    cases = [run["case"] for run in v3["runs"]]
    payload = {
        "schema": "step_19_16_visible_physical_friction_protocol_v4",
        "date": "2026-08-25",
        "status": "frozen_unexecuted",
        "classification": "physical_gripper_baseline_correction_not_machine_learning",
        "v3_failure": item("results/step_19_16_v3_contact_geometry_failure.json"),
        "pilot_ledger": item("results/step_19_16_v4_force_pilot_ledger.json"),
        "definition": item("results/step_19_16_definition.md"),
        "candidate": item("steps/step_19_16_visible_physical_friction_grasp.py"),
        "launcher": item("steps/step_19_16_current_system_check.py"),
        "frozen_parent": item("pick_place_ik.py"),
        "cases": cases,
        "contact_geometry_contract": {
            "surface": "finite_visible_collision_pad_inward_face_3x3_grid",
            "target": "finite_battery_collision_obb",
            "signed_gap": "positive_air_gap_negative_physx_compression",
            "maximum_absolute_gap_mm": 0.20,
            "gate_relaxed_from_v2_v3": False,
        },
        "force_schedule_n": {
            "initial_contact_close": 40.0,
            "old_guide_extraction": 235.0,
            "old_free_transport": 80.0,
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
            "surface_gripper_false": True,
            "staged_force_log_count_each_case": 1,
            "fixed_transport_joint_created_count": 0,
            "new_battery_seated": True,
        },
        "gui_gate": {
            "required_after_machine_pass": True,
            "human_review_required": True,
            "video_created": False,
        },
        "outputs": {
            "raw_dir": "results/development_archive/step_19_16_v4_visible_friction",
            "development": "results/step_19_16_development_v4.json",
        },
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("STEP_19_16_PROTOCOL_V4_BUILD: PASS (negatives retained; staged force and finite pad frozen)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
