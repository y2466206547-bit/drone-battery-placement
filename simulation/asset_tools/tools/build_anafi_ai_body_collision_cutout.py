#!/usr/bin/env python3
"""Cut the official ANAFI battery sweep volume from the body collision mesh.

The visual and factory battery meshes are unchanged.  The low-face empty-body
mesh closes the narrow battery cavity during decimation, so using it directly
creates a false initial penetration.  This offline utility removes only body
triangles whose axis-aligned bounds intersect the audited factory-battery
sweep corridor.  Named Y/Z guides and the compliant +X stop in the simulation
remain the physical authority inside that corridor; the rest of the official
airframe keeps static mesh collision.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import trimesh


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = PROJECT_ROOT / "assets" / "commercial_drones" / "parrot_anafi_ai"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=ASSET_DIR / "anafi_ai_body_empty_collision.glb",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ASSET_DIR / "anafi_ai_body_empty_collision_bay_cutout.glb",
    )
    return parser.parse_args()


# Official battery local envelope with small numerical/guide margins.  X is
# extended rearward so the same opening remains clear throughout extraction.
SWEEP_MIN = np.array([-0.210, -0.0315, -0.0065])
SWEEP_MAX = np.array([-0.0080, 0.0315, 0.0530])


def main() -> None:
    args = parse_args()
    source = args.input.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    scene = trimesh.load(source, force="scene")
    if len(scene.geometry) != 1:
        raise RuntimeError(f"Expected one collision mesh, found {len(scene.geometry)}")
    mesh = next(iter(scene.geometry.values())).copy()
    triangles = mesh.triangles
    triangle_min = triangles.min(axis=1)
    triangle_max = triangles.max(axis=1)
    intersects_sweep = np.all(triangle_max >= SWEEP_MIN, axis=1) & np.all(
        triangle_min <= SWEEP_MAX, axis=1
    )
    kept = ~intersects_sweep
    removed_faces = int(intersects_sweep.sum())
    if removed_faces == 0:
        raise RuntimeError("Battery sweep did not intersect the collision mesh")
    mesh.update_faces(kept)
    mesh.remove_unreferenced_vertices()
    output.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(output)
    print(
        "ANAFI_COLLISION_CUTOUT_RESULT: SUCCESS "
        f"input_faces={len(kept)} removed_faces={removed_faces} "
        f"output_faces={len(mesh.faces)} sweep_min={SWEEP_MIN.tolist()} "
        f"sweep_max={SWEEP_MAX.tolist()} output={output}"
    )


if __name__ == "__main__":
    main()
