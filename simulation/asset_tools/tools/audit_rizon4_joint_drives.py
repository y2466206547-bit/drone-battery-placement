#!/usr/bin/env python3
"""Read effective Rizon4 articulation drive properties without modifying USD."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaacsim import SimulationApp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/step_20_4_9_rizon4_drive_audit.json"),
        help="JSON output path",
    )
    return parser.parse_args()


ARGS = parse_args()
APP = SimulationApp({"headless": True})

import numpy as np
from isaacsim.core.api import World
from isaacsim.core.api.robots import Robot
from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage
from isaacsim.storage.native import get_assets_root_path
from pxr import UsdPhysics


def main() -> None:
    assets_root = get_assets_root_path()
    if not assets_root:
        raise RuntimeError("Isaac Sim assets root is unavailable")

    world = World(stage_units_in_meters=1.0)
    asset_path = assets_root + "/Isaac/Robots/Flexiv/Rizon4/flexiv_rizon4.usd"
    add_reference_to_stage(asset_path, "/World/Rizon4")
    robot = world.scene.add(Robot(prim_path="/World/Rizon4", name="rizon4_drive_audit"))
    world.reset()

    properties = robot.dof_properties
    joints = []
    for index, (name, prop) in enumerate(zip(robot.dof_names, properties)):
        joint = {
            "index": index,
            "name": name,
            "type": int(prop["type"]),
            "drive_mode": int(prop["driveMode"]),
            "lower_rad": float(prop["lower"]),
            "upper_rad": float(prop["upper"]),
            "max_velocity_rad_s": float(prop["maxVelocity"]),
            "max_effort_nm": float(prop["maxEffort"]),
            "stiffness_nm_rad": float(prop["stiffness"]),
            "damping_nms_rad": float(prop["damping"]),
        }
        joints.append(joint)
        print(
            f"{index}: {name} mode={joint['drive_mode']} "
            f"kp={joint['stiffness_nm_rad']:.6g} "
            f"kd={joint['damping_nms_rad']:.6g} "
            f"max_effort={joint['max_effort_nm']:.6g} Nm "
            f"max_velocity={joint['max_velocity_rad_s']:.6g} rad/s"
        )

    stiffness = np.asarray([joint["stiffness_nm_rad"] for joint in joints])
    damping = np.asarray([joint["damping_nms_rad"] for joint in joints])
    max_effort = np.asarray([joint["max_effort_nm"] for joint in joints])
    articulation_view = robot._articulation_view
    effective_masses = np.asarray(articulation_view.get_body_masses()[0], dtype=float)
    effective_inertias = np.asarray(
        articulation_view.get_body_inertias()[0], dtype=float
    ).reshape((-1, 3, 3))
    stage = get_current_stage()
    bodies = []
    for index, (name, mass, inertia) in enumerate(
        zip(articulation_view.body_names, effective_masses, effective_inertias)
    ):
        prim_path = f"/World/Rizon4/{name}"
        prim = stage.GetPrimAtPath(prim_path)
        mass_api = UsdPhysics.MassAPI.Get(stage, prim_path)
        authored_mass = None
        authored_diagonal_inertia = None
        if prim.IsValid() and mass_api:
            mass_value = mass_api.GetMassAttr().Get()
            inertia_value = mass_api.GetDiagonalInertiaAttr().Get()
            if mass_value is not None:
                authored_mass = float(mass_value)
            if inertia_value is not None:
                authored_diagonal_inertia = [float(value) for value in inertia_value]
        eigenvalues = np.linalg.eigvalsh(inertia)
        body = {
            "index": index,
            "name": name,
            "prim_path": prim_path,
            "authored_mass_kg": authored_mass,
            "authored_diagonal_inertia_kg_m2": authored_diagonal_inertia,
            "effective_mass_kg": float(mass),
            "effective_inertia_matrix_kg_m2": inertia.tolist(),
            "effective_inertia_eigenvalues_kg_m2": eigenvalues.tolist(),
            "effective_inertia_positive_definite": bool(np.all(eigenvalues > 0.0)),
        }
        bodies.append(body)
        print(
            f"body {index}: {name} authored_mass={authored_mass} "
            f"effective_mass={mass:.6g} kg inertia_eigen={eigenvalues}"
        )
    result = {
        "asset_path": asset_path,
        "robot_prim_path": "/World/Rizon4",
        "dof_count": len(joints),
        "drive_mode_note": "Isaac Sim: 1=force, 2=acceleration",
        "joints": joints,
        "bodies": bodies,
        "summary": {
            "stiffness_min_nm_rad": float(stiffness.min()),
            "stiffness_max_nm_rad": float(stiffness.max()),
            "damping_min_nms_rad": float(damping.min()),
            "damping_max_nms_rad": float(damping.max()),
            "max_effort_min_nm": float(max_effort.min()),
            "max_effort_max_nm": float(max_effort.max()),
            "effective_mass_min_kg": float(effective_masses.min()),
            "effective_mass_max_kg": float(effective_masses.max()),
            "authored_nonpositive_mass_bodies": [
                body["name"]
                for body in bodies
                if body["authored_mass_kg"] is not None
                and body["authored_mass_kg"] <= 0.0
            ],
            "effective_nonpositive_inertia_bodies": [
                body["name"]
                for body in bodies
                if not body["effective_inertia_positive_definite"]
            ],
        },
    }
    ARGS.output.parent.mkdir(parents=True, exist_ok=True)
    ARGS.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Rizon4 drive audit JSON: {ARGS.output}")


try:
    main()
finally:
    APP.close()
