#!/usr/bin/env python3
"""Audit PhysX's effective inertia for the current empty gripper palm proxy."""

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
        default=Path("results/step_20_4_9_gripper_proxy_inertia_audit.json"),
    )
    return parser.parse_args()


ARGS = parse_args()
APP = SimulationApp({"headless": True})

import numpy as np
from isaacsim.core.api import World
from isaacsim.core.prims import RigidPrim
from isaacsim.core.utils.stage import get_current_stage
from pxr import UsdGeom, UsdPhysics


PALM_PATH = "/World/PhysicalGripper/PalmBody"
PALM_MASS_KG = 0.50


def main() -> None:
    world = World(stage_units_in_meters=1.0)
    prim = UsdGeom.Xform.Define(get_current_stage(), PALM_PATH).GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    mass_api = UsdPhysics.MassAPI.Apply(prim)
    mass_api.CreateMassAttr(PALM_MASS_KG)
    palm = world.scene.add(RigidPrim(PALM_PATH, name="gripper_palm_inertia_audit"))
    world.reset()

    effective_mass = float(np.asarray(palm.get_masses(), dtype=float)[0])
    effective_inertia = np.asarray(palm.get_inertias(), dtype=float)[0].reshape(3, 3)
    eigenvalues = np.linalg.eigvalsh(effective_inertia)
    result = {
        "prim_path": PALM_PATH,
        "authored_mass_kg": PALM_MASS_KG,
        "authored_diagonal_inertia_kg_m2": None,
        "collision_geometry": None,
        "effective_mass_kg": effective_mass,
        "effective_inertia_matrix_kg_m2": effective_inertia.tolist(),
        "effective_inertia_eigenvalues_kg_m2": eigenvalues.tolist(),
    }
    ARGS.output.parent.mkdir(parents=True, exist_ok=True)
    ARGS.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"Palm proxy effective mass={effective_mass:.6g} kg "
        f"inertia_eigen={eigenvalues}"
    )
    print(f"Gripper proxy inertia audit JSON: {ARGS.output}")


try:
    main()
finally:
    APP.close()
