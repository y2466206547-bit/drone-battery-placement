#!/usr/bin/env python3
"""Compose the official Parrot ANAFI Ai body and battery as separate USD assets.

The input meshes are derived from Parrot's public STEP assembly.  No battery or
bay geometry is authored here: this utility only references the separated body
and smart-battery meshes, applies review materials, and optionally moves the
battery rearward to expose the factory sliding interface.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from isaacsim import SimulationApp


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = PROJECT_ROOT / "assets" / "commercial_drones" / "parrot_anafi_ai"
DEFAULT_BODY = ASSET_DIR / "anafi_ai_body_empty_visual.usd"
DEFAULT_BATTERY = ASSET_DIR / "anafi_ai_battery_visual.usd"
DEFAULT_OUTPUT = ASSET_DIR / "anafi_ai_separable_candidate.usda"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--body", type=Path, default=DEFAULT_BODY)
    parser.add_argument("--battery", type=Path, default=DEFAULT_BATTERY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--exploded",
        action="store_true",
        help="Move the battery 180 mm rearward and 35 mm upward for interface review",
    )
    return parser.parse_args()


ARGS = parse_args()
APP = SimulationApp({"headless": True})

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade  # noqa: E402


def material(
    stage: Usd.Stage,
    path: str,
    color: tuple[float, float, float],
    roughness: float,
    metallic: float = 0.0,
) -> UsdShade.Material:
    result = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    result.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return result


def reference_asset(stage: Usd.Stage, path: str, source: Path, output: Path) -> Usd.Prim:
    wrapper = UsdGeom.Xform.Define(stage, path).GetPrim()
    asset = UsdGeom.Xform.Define(stage, f"{path}/Asset").GetPrim()
    asset.GetReferences().AddReference(os.path.relpath(source, output.parent))
    return wrapper


def bind_override(prim: Usd.Prim, review_material: UsdShade.Material) -> None:
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
        review_material,
        bindingStrength=UsdShade.Tokens.strongerThanDescendants,
    )


def build(body: Path, battery: Path, output: Path, exploded: bool) -> None:
    for source in (body, battery):
        if not source.is_file():
            raise FileNotFoundError(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(output))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    root = UsdGeom.Xform.Define(stage, "/AnafiAiSeparableCandidate")
    stage.SetDefaultPrim(root.GetPrim())
    root.GetPrim().SetCustomDataByKey("sourceModel", "Parrot ANAFI Ai official STEP CAD")
    root.GetPrim().SetCustomDataByKey("batteryModeling", "Factory ANA2_BATTERY_ASSY; not self-authored")
    root.GetPrim().SetCustomDataByKey("insertionDirection", "rear-to-front horizontal slide")
    root.GetPrim().SetCustomDataByKey("reviewState", "exploded" if exploded else "assembled")

    body_material = material(stage, "/AnafiAiSeparableCandidate/Materials/Body", (0.055, 0.065, 0.080), 0.34, 0.08)
    battery_material = material(stage, "/AnafiAiSeparableCandidate/Materials/Battery", (0.46, 0.075, 0.030), 0.30, 0.04)

    body_prim = reference_asset(stage, "/AnafiAiSeparableCandidate/BodyEmpty", body, output)
    battery_prim = reference_asset(stage, "/AnafiAiSeparableCandidate/SmartBattery", battery, output)
    bind_override(body_prim, body_material)
    bind_override(battery_prim, battery_material)

    if exploded:
        UsdGeom.XformCommonAPI(battery_prim).SetTranslate(Gf.Vec3d(-0.180, 0.0, 0.035))

    stage.GetRootLayer().Save()
    print(
        "ANAFI_CANDIDATE_BUILD_RESULT: SUCCESS "
        f"output={output} state={'exploded' if exploded else 'assembled'}"
    )


def main() -> None:
    try:
        build(
            ARGS.body.expanduser().resolve(),
            ARGS.battery.expanduser().resolve(),
            ARGS.output.expanduser().resolve(),
            ARGS.exploded,
        )
    finally:
        APP.close()


if __name__ == "__main__":
    main()
