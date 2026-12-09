"""Convert one externally sourced 3D asset to USD with Isaac Sim.

This is an asset-preparation utility, not part of the battery-swap controller.
It keeps materials and the source hierarchy so that candidate commercial drone
models can be inspected before any geometry is connected to the simulation.
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from isaacsim import SimulationApp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input",
        type=Path,
        help="Source DAE/GLB/GLTF/OBJ/FBX/STL file",
    )
    parser.add_argument("output", type=Path, help="Destination USD file")
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Show the Isaac Sim window while converting; headless is the default",
    )
    args, _ = parser.parse_known_args()
    return args


ARGS = parse_args()
APP = SimulationApp({"headless": not ARGS.gui})

import carb  # noqa: E402
import omni.kit.asset_converter  # noqa: E402
from isaacsim.core.utils.extensions import enable_extension  # noqa: E402
from pxr import Usd  # noqa: E402


async def convert(input_path: Path, output_path: Path) -> None:
    enable_extension("omni.kit.asset_converter")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    context = omni.kit.asset_converter.AssetConverterContext()
    context.ignore_materials = False
    context.ignore_animations = True
    context.ignore_camera = True
    context.ignore_light = True
    context.single_mesh = False
    context.merge_all_meshes = False
    context.smooth_normals = True
    context.use_meter_as_world_unit = True
    context.create_world_as_default_root_prim = True
    context.disabling_instancing = True

    def progress_callback(current_step: int, total_steps: int) -> None:
        if total_steps and (current_step == total_steps or current_step % 10 == 0):
            print(f"ASSET_CONVERT_PROGRESS: {current_step}/{total_steps}")

    task = omni.kit.asset_converter.get_instance().create_converter_task(
        str(input_path), str(output_path), progress_callback, context
    )
    success = await task.wait_until_finished()
    if not success:
        message = getattr(task, "get_error_message", lambda: "")()
        carb.log_error(f"Asset conversion failed: {message}")
        raise RuntimeError(message or "Isaac Sim asset converter returned failure")

    stage = Usd.Stage.Open(str(output_path))
    if stage is None:
        raise RuntimeError(f"Converted USD cannot be opened: {output_path}")
    prim_count = sum(1 for _ in stage.Traverse())
    mesh_count = sum(1 for prim in stage.Traverse() if prim.GetTypeName() == "Mesh")
    print(
        "ASSET_CONVERT_RESULT: SUCCESS "
        f"input={input_path} output={output_path} prims={prim_count} meshes={mesh_count}"
    )


def main() -> None:
    input_path = ARGS.input.expanduser().resolve()
    output_path = ARGS.output.expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    try:
        asyncio.get_event_loop().run_until_complete(convert(input_path, output_path))
    finally:
        APP.close()


if __name__ == "__main__":
    main()
