#!/usr/bin/env python3
"""Inspect an Isaac Sim asset after Kit has resolved all remote references."""

from __future__ import annotations

import argparse
import sys

from isaacsim import SimulationApp


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("asset_path", help="Path relative to the Isaac assets root")
parser.add_argument("--prim-path", default="/Asset", help="Stage path used for the reference")
args = parser.parse_args()
sys.stdout.reconfigure(line_buffering=True)

# Prevent application-specific arguments from being forwarded to Kit.
sys.argv = [sys.argv[0]]
simulation_app = SimulationApp({"headless": True})

from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage, is_stage_loading
from isaacsim.storage.native import get_assets_root_path
from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics


def main() -> int:
    assets_root = get_assets_root_path()
    if not assets_root:
        print("ERROR: Isaac assets root is unavailable", file=sys.stderr)
        return 1

    full_path = assets_root + "/" + args.asset_path.lstrip("/")
    add_reference_to_stage(full_path, args.prim_path)
    while is_stage_loading():
        simulation_app.update()

    stage = get_current_stage()
    print(f"Asset: {full_path}")
    root_prim = stage.GetPrimAtPath(args.prim_path)
    bound = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(root_prim)
    aligned_range = bound.ComputeAlignedRange()
    print(f"Bounds min: {aligned_range.GetMin()}")
    print(f"Bounds max: {aligned_range.GetMax()}")
    for prim in stage.TraverseAll():
        if not prim.GetPath().HasPrefix(args.prim_path):
            continue
        flags = []
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            flags.append("ArticulationRoot")
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            flags.append("RigidBody")
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            flags.append("Collision")
        if prim.IsA(UsdPhysics.Joint):
            flags.append("Joint")
        suffix = f" <{', '.join(flags)}>" if flags else ""
        print(f"{prim.GetPath()} [{prim.GetTypeName() or '<untyped>'}]{suffix}")
        if prim.IsA(UsdPhysics.Joint):
            body0 = prim.GetRelationship("physics:body0").GetTargets()
            body1 = prim.GetRelationship("physics:body1").GetTargets()
            print(f"  body0={list(body0)}")
            print(f"  body1={list(body1)}")
            if prim.IsA(UsdPhysics.RevoluteJoint):
                joint = UsdPhysics.RevoluteJoint(prim)
                print(
                    "  limits="
                    f"[{joint.GetLowerLimitAttr().Get()}, {joint.GetUpperLimitAttr().Get()}] deg"
                )
        for schema in prim.GetAppliedSchemas():
            if str(schema).startswith("PhysicsDriveAPI:"):
                print(f"  drive={schema}")
                instance_name = str(schema).split(":", 1)[1]
                drive = UsdPhysics.DriveAPI.Get(prim, instance_name)
                print(
                    "    "
                    f"type={drive.GetTypeAttr().Get()} "
                    f"target={drive.GetTargetPositionAttr().Get()} "
                    f"stiffness={drive.GetStiffnessAttr().Get()} "
                    f"damping={drive.GetDampingAttr().Get()} "
                    f"maxForce={drive.GetMaxForceAttr().Get()}"
                )
            if str(schema).startswith("PhysxMimicJointAPI:"):
                instance_name = str(schema).split(":", 1)[1]
                mimic = PhysxSchema.PhysxMimicJointAPI.Get(prim, instance_name)
                print(
                    "  mimic: "
                    f"axis={instance_name} "
                    f"reference={list(mimic.GetReferenceJointRel().GetTargets())} "
                    f"referenceAxis={mimic.GetReferenceJointAxisAttr().Get()} "
                    f"gearing={mimic.GetGearingAttr().Get()} "
                    f"offset={mimic.GetOffsetAttr().Get()}"
                )
        if prim.HasAPI(UsdPhysics.MaterialAPI):
            material = UsdPhysics.MaterialAPI(prim)
            print(
                "  material: "
                f"static={material.GetStaticFrictionAttr().Get()} "
                f"dynamic={material.GetDynamicFrictionAttr().Get()} "
                f"restitution={material.GetRestitutionAttr().Get()}"
            )
    return 0


try:
    raise SystemExit(main())
finally:
    simulation_app.close()
