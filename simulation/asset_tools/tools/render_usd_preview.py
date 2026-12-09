"""Render a normalized static preview of a USD asset with Isaac Sim.

The utility creates a temporary in-memory stage, frames the referenced asset
from an oblique view, and saves one PNG.  It does not add physics or modify the
source USD, so a visual candidate can be reviewed before simulation integration.
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from isaacsim import SimulationApp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="USD asset to preview")
    parser.add_argument("output", type=Path, help="Output PNG path")
    parser.add_argument("--width", type=int, default=1400)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument(
        "--view",
        choices=("oblique", "front", "back", "top", "bottom"),
        default="oblique",
        help="Review direction; front looks along world +Y toward the asset",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Show the automatically framed review scene in the Isaac Sim GUI",
    )
    parser.add_argument(
        "--keep-open",
        action="store_true",
        help="Keep the GUI open after the preview capture until the user closes it",
    )
    args, _ = parser.parse_known_args()
    if args.keep_open and not args.gui:
        parser.error("--keep-open requires --gui")
    return args


ARGS = parse_args()
APP = SimulationApp(
    {"headless": not ARGS.gui, "width": ARGS.width, "height": ARGS.height}
)

import omni.usd  # noqa: E402
import carb  # noqa: E402
from isaacsim.core.utils.stage import add_reference_to_stage  # noqa: E402
from isaacsim.core.utils.viewports import set_camera_view  # noqa: E402
from omni.kit.viewport.utility import (  # noqa: E402
    capture_viewport_to_file,
    get_active_viewport,
)
from pxr import Gf, Usd, UsdGeom, UsdLux  # noqa: E402


def world_bounds(stage: Usd.Stage, prim_path: str) -> tuple[Gf.Vec3d, Gf.Vec3d]:
    prim = stage.GetPrimAtPath(prim_path)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    box = cache.ComputeWorldBound(prim).ComputeAlignedBox()
    return Gf.Vec3d(box.GetMin()), Gf.Vec3d(box.GetMax())


def render(input_path: Path, output_path: Path) -> None:
    context = omni.usd.get_context()
    context.new_stage()
    carb.settings.get_settings().set("/app/viewport/grid/enabled", False)
    APP.update()
    add_reference_to_stage(str(input_path), "/World/Candidate")
    dome = UsdLux.DomeLight.Define(context.get_stage(), "/World/PreviewDome")
    dome.CreateIntensityAttr(360.0)
    key = UsdLux.DistantLight.Define(context.get_stage(), "/World/PreviewKey")
    key.CreateIntensityAttr(1800.0)
    key.CreateAngleAttr(3.0)
    UsdGeom.XformCommonAPI(key).SetRotate(Gf.Vec3f(-38.0, 28.0, -22.0))
    fill = UsdLux.DistantLight.Define(context.get_stage(), "/World/PreviewFill")
    fill.CreateIntensityAttr(700.0)
    fill.CreateAngleAttr(5.0)
    fill.CreateColorAttr(Gf.Vec3f(0.72, 0.82, 1.0))
    UsdGeom.XformCommonAPI(fill).SetRotate(Gf.Vec3f(-24.0, -135.0, 18.0))
    for _ in range(30):
        APP.update()

    stage = context.get_stage()
    lower, upper = world_bounds(stage, "/World/Candidate")
    center = (lower + upper) * 0.5
    extent = upper - lower
    radius = max(float(extent[0]), float(extent[1]), float(extent[2]))
    if radius <= 0.0:
        raise RuntimeError(f"Asset has an empty bounding box: {input_path}")

    view_offsets = {
        "oblique": Gf.Vec3d(radius * 0.95, radius * 0.80, radius * 1.15),
        "front": Gf.Vec3d(0.0, -radius * 1.55, radius * 0.08),
        "back": Gf.Vec3d(0.0, radius * 1.55, radius * 0.08),
        "top": Gf.Vec3d(0.0, 0.0, radius * 1.55),
        "bottom": Gf.Vec3d(0.0, 0.0, -radius * 1.55),
    }
    eye = center + view_offsets[ARGS.view]
    set_camera_view(eye=list(eye), target=list(center), camera_prim_path="/OmniverseKit_Persp")
    viewport = get_active_viewport()
    viewport.set_texture_resolution((ARGS.width, ARGS.height))

    for _ in range(40):
        APP.update()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    capture = capture_viewport_to_file(viewport, file_path=str(output_path), is_hdr=False)
    capture_future = asyncio.ensure_future(capture.wait_for_result(completion_frames=30))
    for _ in range(360):
        APP.update()
        if capture_future.done():
            break
    if not capture_future.done() or not capture_future.result():
        raise RuntimeError("Viewport capture did not complete within 360 Kit updates")
    print(
        "ASSET_PREVIEW_RESULT: SUCCESS "
        f"output={output_path} bounds_min={tuple(lower)} bounds_max={tuple(upper)}"
    )
    if ARGS.keep_open:
        print("ASSET_PREVIEW_GUI: READY; close the Isaac Sim window to exit")
        while APP.is_running():
            APP.update()


def main() -> None:
    input_path = ARGS.input.expanduser().resolve()
    output_path = ARGS.output.expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    try:
        render(input_path, output_path)
    finally:
        APP.close()


if __name__ == "__main__":
    main()
