#!/usr/bin/env python3
"""Step 18 probe: import the downloaded Robotiq 2F-85 URDF in Isaac Sim.

This script is intentionally isolated from the main battery-swap simulation.
It verifies whether the ROS-Industrial Robotiq 2F-85 mesh/URDF assembly can be
parsed by Isaac Sim before the model is integrated into `pick_place_ik.py`.
"""

from __future__ import annotations

from pathlib import Path

from isaacsim import SimulationApp


ROOT = Path(__file__).resolve().parents[2]
URDF_PATH = ROOT / "assets" / "robotiq_2f85" / "urdf" / "robotiq_arg2f_85_expanded.urdf"
USD_DIR = ROOT / "assets" / "robotiq_2f85" / "usd"
USD_PATH = USD_DIR / "robotiq_arg2f_85_imported.usd"


def main() -> None:
    app = SimulationApp({"headless": True, "renderer": "RaytracedLighting"})

    import omni.kit.commands
    import omni.usd
    from pxr import UsdPhysics

    USD_DIR.mkdir(parents=True, exist_ok=True)

    status, import_config = omni.kit.commands.execute("URDFCreateImportConfig")
    if not status:
        raise RuntimeError("URDFCreateImportConfig failed")

    import_config.merge_fixed_joints = False
    import_config.convex_decomp = False
    import_config.import_inertia_tensor = True
    import_config.fix_base = True
    import_config.distance_scale = 1.0
    import_config.make_default_prim = True

    status, prim_path = omni.kit.commands.execute(
        "URDFParseAndImportFile",
        urdf_path=str(URDF_PATH),
        import_config=import_config,
        dest_path=str(USD_PATH),
        get_articulation_root=True,
    )
    if not status:
        raise RuntimeError(f"URDF import failed for {URDF_PATH}")

    stage = omni.usd.get_context().get_stage()
    app.update()

    prims = [prim for prim in stage.Traverse()]
    joint_prims = [prim for prim in prims if prim.IsA(UsdPhysics.Joint)]
    articulation_prim = stage.GetPrimAtPath(prim_path)
    usd_files = sorted(path.name for path in USD_DIR.glob("*.usd*"))

    print("RESULT: SUCCESS")
    print(f"URDF: {URDF_PATH}")
    print(f"IMPORTED_PRIM_PATH: {prim_path}")
    print(f"ARTICULATION_PRIM_VALID: {articulation_prim.IsValid()}")
    print(f"PRIM_COUNT: {len(prims)}")
    print(f"JOINT_COUNT: {len(joint_prims)}")
    print(f"USD_OUTPUT_DIR: {USD_DIR}")
    print(f"USD_OUTPUT_PATH: {USD_PATH}")
    print(f"USD_FILES: {', '.join(usd_files) if usd_files else '(none)'}")

    app.close()


if __name__ == "__main__":
    main()
