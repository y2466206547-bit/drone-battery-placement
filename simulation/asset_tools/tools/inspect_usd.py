#!/usr/bin/env python3
"""Read-only structural inspection of a USD scene.

This script opens an existing USD stage and prints structural and physics
metadata. It never saves, exports, flattens, or otherwise writes the stage.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable, Sequence

try:
    from pxr import Usd, UsdGeom, UsdPhysics
except ImportError as exc:
    print(
        "ERROR: pxr is unavailable. Run this script with Isaac Sim's Python: "
        "/home/roboticlab/isaacsim/python.sh inspect_usd.py <scene.usd>",
        file=sys.stderr,
    )
    raise SystemExit(2) from exc


ROBOT_NAME_HINTS = (
    "robot",
    "arm",
    "manipulator",
    "franka",
    "panda",
    "ur3",
    "ur5",
    "ur10",
    "kinova",
    "kuka",
    "fetch",
)
END_EFFECTOR_HINTS = (
    "end_effector",
    "endeffector",
    "ee_link",
    "tool0",
    "tool_tip",
    "tooltip",
    "tcp",
    "flange",
    "wrist_3_link",
    "gripper",
    "hand",
)
GRIPPER_JOINT_HINTS = (
    "gripper",
    "finger",
    "jaw",
    "knuckle",
    "mimic",
)
OBJECT_HINTS = (
    "cube",
    "cuboid",
    "block",
    "box",
    "object",
    "item",
    "target",
    "workpiece",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect a USD scene without starting SimulationApp or modifying it."
    )
    parser.add_argument("usd_path", help="Path to the USD, USDA, USDC, or USDZ file")
    return parser.parse_args()


def heading(title: str) -> None:
    print(f"\n=== {title} ===")


def prim_type(prim: Usd.Prim) -> str:
    return prim.GetTypeName() or "<untyped>"


def has_name_hint(prim: Usd.Prim, hints: Sequence[str]) -> bool:
    text = str(prim.GetPath()).lower()
    return any(hint in text for hint in hints)


def is_descendant_or_self(prim: Usd.Prim, ancestor: Usd.Prim | None) -> bool:
    if ancestor is None:
        return False
    return prim.GetPath().HasPrefix(ancestor.GetPath())


def get_drive_instances(prim: Usd.Prim) -> list[str]:
    """Return every multiple-apply PhysicsDriveAPI instance on a Prim."""
    instances: set[str] = set()

    for schema in prim.GetAppliedSchemas():
        schema_name = str(schema)
        prefix = "PhysicsDriveAPI:"
        if schema_name.startswith(prefix):
            instances.add(schema_name[len(prefix) :])

    # Also recognize authored Drive properties. This handles stages whose
    # applied-schema metadata is incomplete or produced by older tooling.
    for prop in prim.GetProperties():
        parts = prop.GetName().split(":")
        if len(parts) >= 3 and parts[0] == "drive":
            instances.add(parts[1])

    return sorted(instance for instance in instances if instance)


def print_stage_metadata(stage: Usd.Stage) -> None:
    heading("Stage metadata")
    default_prim = stage.GetDefaultPrim()
    print(f"metersPerUnit: {UsdGeom.GetStageMetersPerUnit(stage)}")
    print(f"upAxis: {UsdGeom.GetStageUpAxis(stage)}")
    print(
        "defaultPrim: "
        + (str(default_prim.GetPath()) if default_prim and default_prim.IsValid() else "<none>")
    )


def print_hierarchy(prims: Sequence[Usd.Prim]) -> None:
    heading("Complete Prim hierarchy")
    if not prims:
        print("<empty stage>")
        return

    for prim in prims:
        depth = max(0, len(prim.GetPath().GetPrefixes()) - 1)
        print(f"{'  ' * depth}{prim.GetName()} [{prim_type(prim)}] ({prim.GetPath()})")


def print_prim_list(title: str, prims: Iterable[Usd.Prim]) -> None:
    heading(title)
    items = list(prims)
    if not items:
        print("<none>")
        return
    for prim in items:
        print(f"{prim.GetPath()} [{prim_type(prim)}]")


def relation_targets(prim: Usd.Prim, relation_name: str) -> str:
    relation = prim.GetRelationship(relation_name)
    if not relation:
        return "<none>"
    targets = relation.GetTargets()
    return ", ".join(str(path) for path in targets) if targets else "<none>"


def print_joints(joints: Sequence[Usd.Prim]) -> None:
    heading("Joints")
    if not joints:
        print("<none>")
        return

    for prim in joints:
        print(f"{prim.GetPath()} [{prim_type(prim)}]")
        print(f"  body0: {relation_targets(prim, 'physics:body0')}")
        print(f"  body1: {relation_targets(prim, 'physics:body1')}")


def compact_value(value: object, limit: int = 160) -> str:
    text = repr(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def print_drives(drives: Sequence[tuple[Usd.Prim, str]]) -> None:
    heading("Drives")
    if not drives:
        print("<none>")
        return

    for prim, instance in drives:
        print(f"{prim.GetPath()} [instance={instance}, primType={prim_type(prim)}]")
        prefix = f"drive:{instance}:"
        properties = sorted(
            (prop for prop in prim.GetProperties() if prop.GetName().startswith(prefix)),
            key=lambda prop: prop.GetName(),
        )
        for prop in properties:
            attribute = prim.GetAttribute(prop.GetName())
            if attribute:
                print(f"  {prop.GetName()}: {compact_value(attribute.Get())}")
            else:
                relationship = prim.GetRelationship(prop.GetName())
                targets = ", ".join(str(path) for path in relationship.GetTargets())
                print(f"  {prop.GetName()}: {targets or '<none>'}")


def choose_robot_root(
    articulation_roots: Sequence[Usd.Prim],
    joints: Sequence[Usd.Prim],
    rigid_bodies: Sequence[Usd.Prim],
) -> Usd.Prim | None:
    if not articulation_roots:
        return None

    def score(root: Usd.Prim) -> tuple[int, int, int]:
        name_score = 100 if has_name_hint(root, ROBOT_NAME_HINTS) else 0
        joint_count = sum(is_descendant_or_self(joint, root) for joint in joints)
        body_count = sum(is_descendant_or_self(body, root) for body in rigid_bodies)
        return name_score + joint_count * 10 + body_count, joint_count, body_count

    return max(articulation_roots, key=score)


def print_inferences(
    prims: Sequence[Usd.Prim],
    articulation_roots: Sequence[Usd.Prim],
    rigid_bodies: Sequence[Usd.Prim],
    collisions: Sequence[Usd.Prim],
    joints: Sequence[Usd.Prim],
) -> None:
    heading("Heuristic scene-role identification")
    robot_root = choose_robot_root(articulation_roots, joints, rigid_bodies)
    print(
        "robot root: "
        + (str(robot_root.GetPath()) if robot_root is not None else "<not confidently identified>")
    )

    end_effectors = [
        prim
        for prim in prims
        if has_name_hint(prim, END_EFFECTOR_HINTS)
        and (robot_root is None or is_descendant_or_self(prim, robot_root))
    ]
    print("end-effector candidates:")
    if end_effectors:
        for prim in end_effectors:
            print(f"  {prim.GetPath()} [{prim_type(prim)}]")
    else:
        print("  <not confidently identified>")

    gripper_joints = [joint for joint in joints if has_name_hint(joint, GRIPPER_JOINT_HINTS)]
    print("gripper-joint candidates:")
    if gripper_joints:
        for joint in gripper_joints:
            print(f"  {joint.GetPath()} [{prim_type(joint)}]")
    else:
        print("  <not confidently identified>")

    physics_prims = set(rigid_bodies) | set(collisions)
    object_candidates = [
        prim
        for prim in prims
        if has_name_hint(prim, OBJECT_HINTS)
        and (prim in physics_prims or prim.IsA(UsdGeom.Gprim))
        and not is_descendant_or_self(prim, robot_root)
    ]
    if not object_candidates:
        object_candidates = [
            prim
            for prim in rigid_bodies
            if not is_descendant_or_self(prim, robot_root)
        ]

    print("object/block candidates:")
    if object_candidates:
        for prim in object_candidates:
            print(f"  {prim.GetPath()} [{prim_type(prim)}]")
    else:
        print("  <not confidently identified>")


def main() -> int:
    args = parse_args()
    usd_path = Path(args.usd_path).expanduser()

    if not usd_path.is_file():
        print(f"ERROR: USD file does not exist: {usd_path}", file=sys.stderr)
        return 2

    # LoadAll gives the most complete available hierarchy. Stage.Open and all
    # operations below are read-only; this script never calls Save or Export.
    stage = Usd.Stage.Open(str(usd_path), load=Usd.Stage.LoadAll)
    if stage is None:
        print(f"ERROR: failed to open USD stage: {usd_path}", file=sys.stderr)
        return 1

    prims = list(stage.TraverseAll())
    articulation_roots = [
        prim for prim in prims if prim.HasAPI(UsdPhysics.ArticulationRootAPI)
    ]
    rigid_bodies = [prim for prim in prims if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
    collisions = [prim for prim in prims if prim.HasAPI(UsdPhysics.CollisionAPI)]
    joints = [prim for prim in prims if prim.IsA(UsdPhysics.Joint)]
    drives = [
        (prim, instance)
        for prim in prims
        for instance in get_drive_instances(prim)
    ]

    print(f"USD: {usd_path.resolve()}")
    print_stage_metadata(stage)
    print_hierarchy(prims)
    print_prim_list("Articulation Roots", articulation_roots)
    print_prim_list("Rigid Bodies", rigid_bodies)
    print_prim_list("Collisions", collisions)
    print_joints(joints)
    print_drives(drives)
    print_inferences(
        prims,
        articulation_roots,
        rigid_bodies,
        collisions,
        joints,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
