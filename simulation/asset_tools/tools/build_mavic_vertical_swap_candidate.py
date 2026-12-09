#!/usr/bin/env python3
"""Build a Mavic 3 carrier with a replaceable rear vertical battery module.

The downloaded Mavic mesh remains an untouched referenced asset.  This tool
creates a separate USD composition containing a geometry-audited adapter deck,
deep bay shell and partially extracted engineering-equivalent battery.  The
module is not DJI production geometry; physical mass, contact and the dynamic
batteries remain parameterized in ``pick_place_ik.py``.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from isaacsim import SimulationApp


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = (
    PROJECT_ROOT
    / "assets"
    / "commercial_drones"
    / "mavic_3_cine"
    / "mavic_3_cine_visual_textured.usd"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "assets"
    / "commercial_drones"
    / "mavic_3_cine"
    / "mavic_3_vertical_swap_candidate.usda"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--carrier-span",
        type=float,
        default=0.65,
        help="Target X/Y propeller span of the visual carrier in metres",
    )
    parser.add_argument(
        "--battery-lift",
        type=float,
        default=0.015,
        help="Battery bottom offset above the bay floor for interface review",
    )
    return parser.parse_args()


ARGS = parse_args()
APP = SimulationApp({"headless": True})

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade  # noqa: E402


BATTERY_SIZE = Gf.Vec3d(0.078, 0.046, 0.105)
BAY_CLEARANCE = 0.002
BAY_DEPTH = 0.065
BAY_WALL = 0.008
LANDING_CLEARANCE = 0.030
# Keep the carrier registration unchanged and move the independent module to
# the rear.  A dense 11x11 triangle audit over the 98x66 mm footprint measured
# a 171.66 mm maximum source surface height at y=-100 mm; the 178 mm floor
# therefore leaves 6.34 mm of vertical geometry clearance.
CARRIER_FORWARD_OFFSET = 0.025
MODULE_CENTER_Y = -0.100
BAY_FLOOR_Z = 0.178


def create_material(
    stage: Usd.Stage,
    path: str,
    color: tuple[float, float, float],
    roughness: float,
    metallic: float = 0.0,
) -> UsdShade.Material:
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(*color)
    )
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    material.CreateSurfaceOutput().ConnectToSource(
        shader.ConnectableAPI(), "surface"
    )
    return material


def bind_material(prim: Usd.Prim, material: UsdShade.Material) -> None:
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)


def add_cube(
    stage: Usd.Stage,
    path: str,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    material: UsdShade.Material,
) -> Usd.Prim:
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xform = UsdGeom.XformCommonAPI(cube)
    xform.SetTranslate(Gf.Vec3d(*center))
    xform.SetScale(Gf.Vec3f(*size))
    bind_material(cube.GetPrim(), material)
    return cube.GetPrim()


def add_beveled_prism(
    stage: Usd.Stage,
    path: str,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    bevel: float,
    material: UsdShade.Material,
) -> Usd.Prim:
    """Create an octagonal rectangular prism with clipped vertical corners."""
    sx, sy, sz = size
    hx, hy, hz = sx / 2.0, sy / 2.0, sz / 2.0
    bevel = min(bevel, hx * 0.45, hy * 0.45)
    ring = [
        (-hx + bevel, -hy),
        (hx - bevel, -hy),
        (hx, -hy + bevel),
        (hx, hy - bevel),
        (hx - bevel, hy),
        (-hx + bevel, hy),
        (-hx, hy - bevel),
        (-hx, -hy + bevel),
    ]
    points = [Gf.Vec3f(x, y, -hz) for x, y in ring]
    points.extend(Gf.Vec3f(x, y, hz) for x, y in ring)
    counts = [8, 8] + [4] * 8
    indices = list(reversed(range(8))) + list(range(8, 16))
    for index in range(8):
        next_index = (index + 1) % 8
        indices.extend([index, next_index, next_index + 8, index + 8])

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    UsdGeom.XformCommonAPI(mesh).SetTranslate(Gf.Vec3d(*center))
    bind_material(mesh.GetPrim(), material)
    return mesh.GetPrim()


def source_bounds(source: Path) -> tuple[Gf.Vec3d, Gf.Vec3d]:
    source_stage = Usd.Stage.Open(str(source))
    if source_stage is None:
        raise RuntimeError(f"Unable to open source USD: {source}")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    bounds = cache.ComputeWorldBound(source_stage.GetPseudoRoot()).ComputeAlignedBox()
    return Gf.Vec3d(bounds.GetMin()), Gf.Vec3d(bounds.GetMax())


def build(source: Path, output: Path) -> None:
    lower, upper = source_bounds(source)
    source_size = upper - lower
    horizontal_source_span = max(float(source_size[0]), float(source_size[2]))
    if horizontal_source_span <= 0.0:
        raise RuntimeError(f"Source asset has an empty horizontal extent: {source}")
    carrier_scale = ARGS.carrier_span / horizontal_source_span

    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(output))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    root = UsdGeom.Xform.Define(stage, "/MavicVerticalSwapCandidate")
    stage.SetDefaultPrim(root.GetPrim())
    root.GetPrim().SetCustomDataByKey(
        "modelingBoundary",
        "Existing CC-BY visual carrier plus an independent research battery module; not DJI CAD",
    )
    root.GetPrim().SetCustomDataByKey("carrierScale", carrier_scale)

    source_center = (lower + upper) * 0.5
    drone_registration = UsdGeom.Xform.Define(
        stage, "/MavicVerticalSwapCandidate/DroneVisual"
    )
    drone_asset = UsdGeom.Xform.Define(
        stage, "/MavicVerticalSwapCandidate/DroneVisual/Asset"
    )
    relative_reference = os.path.relpath(source, output.parent)
    drone_asset.GetPrim().GetReferences().AddReference(relative_reference)
    # Apply registration on a wrapper above the referenced default prim.  The
    # converted GLB already authors its own transform-op stack, so applying new
    # common ops directly on the reference prim would be incompatible.
    drone_xform = UsdGeom.XformCommonAPI(drone_registration)
    # Source GLB is Y-up.  +90 degrees around X maps its Y height to stage Z.
    drone_xform.SetTranslate(
        Gf.Vec3d(
            -carrier_scale * float(source_center[0]),
            carrier_scale * float(source_center[2]) + CARRIER_FORWARD_OFFSET,
            LANDING_CLEARANCE - carrier_scale * float(lower[1]),
        )
    )
    drone_xform.SetRotate(
        Gf.Vec3f(90.0, 0.0, 0.0), UsdGeom.XformCommonAPI.RotationOrderXYZ
    )
    drone_xform.SetScale(Gf.Vec3f(carrier_scale))

    # The module is intentionally independent of the source mesh.  Its anchor
    # can be re-audited and replaced when the final UAV and real battery
    # geometry are known.
    bay_floor_z = BAY_FLOOR_Z
    module = UsdGeom.Xform.Define(
        stage, "/MavicVerticalSwapCandidate/VerticalSwapModule"
    )
    UsdGeom.XformCommonAPI(module).SetTranslate(Gf.Vec3d(0.0, MODULE_CENTER_Y, 0.0))
    module.GetPrim().SetCustomDataByKey(
        "bayAnchorPoseM", Gf.Vec3d(0.0, MODULE_CENTER_Y, bay_floor_z)
    )
    module.GetPrim().SetCustomDataByKey("roofAuditMaximumM", 0.17166)
    module.GetPrim().SetCustomDataByKey("roofClearanceM", bay_floor_z - 0.17166)
    module.GetPrim().SetCustomDataByKey("batterySizeM", BATTERY_SIZE)
    module.GetPrim().SetCustomDataByKey("bayDepthM", BAY_DEPTH)
    module.GetPrim().SetCustomDataByKey("singleSideClearanceM", BAY_CLEARANCE)

    module_root = "/MavicVerticalSwapCandidate/VerticalSwapModule"
    materials_root = "/MavicVerticalSwapCandidate/Materials"
    shell = create_material(stage, f"{materials_root}/Shell", (0.055, 0.070, 0.085), 0.34, 0.18)
    rim = create_material(stage, f"{materials_root}/Rim", (0.18, 0.22, 0.26), 0.28, 0.32)
    liner = create_material(stage, f"{materials_root}/Liner", (0.012, 0.016, 0.020), 0.58)
    battery = create_material(stage, f"{materials_root}/Battery", (0.075, 0.095, 0.110), 0.30, 0.10)
    accent = create_material(stage, f"{materials_root}/Accent", (0.92, 0.39, 0.055), 0.26, 0.18)
    status = create_material(stage, f"{materials_root}/Status", (0.08, 0.42, 0.92), 0.22, 0.05)

    inner_x = float(BATTERY_SIZE[0]) + 2.0 * BAY_CLEARANCE
    inner_y = float(BATTERY_SIZE[1]) + 2.0 * BAY_CLEARANCE
    outer_x = inner_x + 2.0 * BAY_WALL
    outer_y = inner_y + 2.0 * BAY_WALL

    # The audited deck stays entirely above the original mesh.  It carries the
    # rear cassette without cutting or visually burying the battery in the
    # downloaded commercial body.
    add_beveled_prism(
        stage,
        f"{module_root}/AdapterDeck",
        (0.0, 0.0, bay_floor_z - 0.003),
        (outer_x + 0.012, outer_y + 0.012, 0.006),
        0.010,
        shell,
    )
    add_beveled_prism(
        stage,
        f"{module_root}/AdapterFairing",
        (0.0, 0.0, bay_floor_z + BAY_DEPTH - 0.018),
        (outer_x + 0.018, outer_y + 0.016, 0.036),
        0.010,
        shell,
    )
    add_cube(
        stage,
        f"{module_root}/DarkWell",
        (0.0, 0.0, bay_floor_z + 0.001),
        (inner_x, inner_y, 0.003),
        liner,
    )

    wall_center_z = bay_floor_z + BAY_DEPTH / 2.0
    for label, sign in (("XMinus", -1.0), ("XPlus", 1.0)):
        add_cube(
            stage,
            f"{module_root}/BayWall{label}",
            (sign * (inner_x + BAY_WALL) / 2.0, 0.0, wall_center_z),
            (BAY_WALL, outer_y, BAY_DEPTH),
            shell,
        )
        add_cube(
            stage,
            f"{module_root}/Rim{label}",
            (sign * (inner_x + BAY_WALL) / 2.0, 0.0, bay_floor_z + BAY_DEPTH + 0.004),
            (BAY_WALL + 0.004, outer_y + 0.006, 0.008),
            rim,
        )
    for label, sign in (("YMinus", -1.0), ("YPlus", 1.0)):
        # Split side walls preserve the Robotiq fingertip access window.
        segment_x = 0.018
        segment_center_x = inner_x / 2.0 - segment_x / 2.0
        for end_label, x_sign in (("Left", -1.0), ("Right", 1.0)):
            add_cube(
                stage,
                f"{module_root}/BayWall{label}{end_label}",
                (x_sign * segment_center_x, sign * (inner_y + BAY_WALL) / 2.0, wall_center_z),
                (segment_x, BAY_WALL, BAY_DEPTH),
                shell,
            )
            add_cube(
                stage,
                f"{module_root}/Rim{label}{end_label}",
                (
                    x_sign * segment_center_x,
                    sign * (inner_y + BAY_WALL) / 2.0,
                    bay_floor_z + BAY_DEPTH + 0.004,
                ),
                (segment_x + 0.003, BAY_WALL + 0.004, 0.008),
                rim,
            )

    battery_bottom_z = bay_floor_z + ARGS.battery_lift
    battery_center_z = battery_bottom_z + float(BATTERY_SIZE[2]) / 2.0
    battery_root = f"{module_root}/Battery"
    add_beveled_prism(
        stage,
        f"{battery_root}/Body",
        (0.0, 0.0, battery_center_z),
        tuple(float(value) for value in BATTERY_SIZE),
        0.006,
        battery,
    )
    add_beveled_prism(
        stage,
        f"{battery_root}/TopShoulder",
        (0.0, 0.0, battery_bottom_z + float(BATTERY_SIZE[2]) + 0.005),
        (0.066, 0.040, 0.012),
        0.004,
        shell,
    )
    add_beveled_prism(
        stage,
        f"{battery_root}/LowerBumper",
        (0.0, 0.0, battery_bottom_z + 0.0045),
        (0.070, 0.041, 0.009),
        0.004,
        liner,
    )
    add_cube(
        stage,
        f"{battery_root}/StatusPanel",
        (0.0, -float(BATTERY_SIZE[1]) / 2.0 - 0.0015, battery_center_z + 0.012),
        (0.044, 0.003, 0.026),
        liner,
    )
    for index in range(4):
        add_cube(
            stage,
            f"{battery_root}/StatusIndicator{index + 1}",
            (
                (index - 1.5) * 0.009,
                -float(BATTERY_SIZE[1]) / 2.0 - 0.0032,
                battery_center_z + 0.016,
            ),
            (0.0055, 0.0010, 0.0055),
            status,
        )
    for side_label, y_sign in (("Front", -1.0), ("Rear", 1.0)):
        for rail_label, x_sign in (("Left", -1.0), ("Right", 1.0)):
            add_cube(
                stage,
                f"{battery_root}/GuideRib{side_label}{rail_label}",
                (
                    x_sign * 0.023,
                    y_sign * (float(BATTERY_SIZE[1]) / 2.0 + 0.0010),
                    battery_center_z - 0.012,
                ),
                (0.010, 0.0020, 0.044),
                rim,
            )
    add_cube(
        stage,
        f"{battery_root}/TerminalBlock",
        (
            0.0,
            float(BATTERY_SIZE[1]) / 2.0 + 0.0015,
            battery_bottom_z + 0.018,
        ),
        (0.034, 0.003, 0.015),
        accent,
    )
    for label, sign in (("Left", -1.0), ("Right", 1.0)):
        add_cube(
            stage,
            f"{battery_root}/HandlePost{label}",
            (sign * 0.021, 0.0, battery_bottom_z + float(BATTERY_SIZE[2]) + 0.013),
            (0.008, 0.018, 0.026),
            accent,
        )
    add_beveled_prism(
        stage,
        f"{battery_root}/HandleCrossbar",
        (0.0, 0.0, battery_bottom_z + float(BATTERY_SIZE[2]) + 0.030),
        (0.050, 0.018, 0.008),
        0.004,
        accent,
    )

    stage.GetRootLayer().Save()
    print(
        "MAVIC_SWAP_CANDIDATE_RESULT: SUCCESS "
        f"output={output} carrier_scale={carrier_scale:.8f} "
        f"bay_floor_z={bay_floor_z:.5f} battery_lift={ARGS.battery_lift:.5f}"
    )


def main() -> None:
    source = ARGS.input.expanduser().resolve()
    output = ARGS.output.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    try:
        build(source, output)
    finally:
        APP.close()


if __name__ == "__main__":
    main()
