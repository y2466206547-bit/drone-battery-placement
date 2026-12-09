#!/usr/bin/env python3
"""Audit the Mavic mesh below a proposed vertical battery bay.

The tool reads the downloaded GLB directly, applies the same registration as
``build_mavic_vertical_swap_candidate.py``, and casts vertical rays through a
rectangular grid.  It reports the highest carrier surface below each sample so
the bay floor can be placed from measured geometry instead of a viewport
estimate.  The input asset is opened read-only and is never modified.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = (
    PROJECT_ROOT
    / "assets_sources"
    / "mavic_3_cine_cc_by_4_0"
    / "prepared"
    / "dji_mavic_3_png.glb"
)
LANDING_CLEARANCE = 0.030
CARRIER_FORWARD_OFFSET = 0.025
COMPONENT_DTYPES = {
    5120: np.dtype("i1"),
    5121: np.dtype("u1"),
    5122: np.dtype("<i2"),
    5123: np.dtype("<u2"),
    5125: np.dtype("<u4"),
    5126: np.dtype("<f4"),
}
TYPE_WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", default=DEFAULT_INPUT)
    parser.add_argument("--carrier-span", type=float, default=0.65)
    parser.add_argument("--center-x", type=float, default=0.0)
    parser.add_argument("--center-y", type=float, default=0.0)
    parser.add_argument("--size-x", type=float, default=0.090)
    parser.add_argument("--size-y", type=float, default=0.060)
    parser.add_argument("--samples-x", type=int, default=7)
    parser.add_argument("--samples-y", type=int, default=7)
    return parser.parse_args()


def load_glb(path: Path) -> tuple[dict, bytes]:
    data = path.read_bytes()
    if len(data) < 20 or data[:4] != b"glTF":
        raise ValueError(f"not a binary glTF file: {path}")
    _, version, total_length = struct.unpack_from("<4sII", data, 0)
    if version != 2 or total_length != len(data):
        raise ValueError(f"unsupported or truncated GLB: version={version}")
    cursor = 12
    document: dict | None = None
    binary = b""
    while cursor < len(data):
        chunk_length, chunk_type = struct.unpack_from("<II", data, cursor)
        cursor += 8
        chunk = data[cursor : cursor + chunk_length]
        cursor += chunk_length
        if chunk_type == 0x4E4F534A:
            document = json.loads(chunk.decode("utf-8").rstrip("\x00 \t\r\n"))
        elif chunk_type == 0x004E4942:
            binary = chunk
    if document is None or not binary:
        raise ValueError("GLB is missing its JSON or binary chunk")
    return document, binary


def accessor_array(document: dict, binary: bytes, accessor_index: int) -> np.ndarray:
    accessor = document["accessors"][accessor_index]
    view = document["bufferViews"][accessor["bufferView"]]
    dtype = COMPONENT_DTYPES[accessor["componentType"]]
    width = TYPE_WIDTHS[accessor["type"]]
    count = int(accessor["count"])
    offset = int(view.get("byteOffset", 0)) + int(accessor.get("byteOffset", 0))
    packed_stride = dtype.itemsize * width
    stride = int(view.get("byteStride", packed_stride))
    if stride == packed_stride:
        array = np.frombuffer(binary, dtype=dtype, count=count * width, offset=offset)
        return array.reshape(count, width)
    array = np.ndarray(
        shape=(count, width),
        dtype=dtype,
        buffer=binary,
        offset=offset,
        strides=(stride, dtype.itemsize),
    )
    return np.asarray(array)


def quaternion_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    quaternion = np.array([w, x, y, z], dtype=np.float64)
    norm = float(np.dot(quaternion, quaternion))
    if norm < 1.0e-15:
        return np.eye(4)
    quaternion *= np.sqrt(2.0 / norm)
    outer = np.outer(quaternion, quaternion)
    return np.array(
        [
            [1.0 - outer[2, 2] - outer[3, 3], outer[1, 2] - outer[3, 0], outer[1, 3] + outer[2, 0], 0.0],
            [outer[1, 2] + outer[3, 0], 1.0 - outer[1, 1] - outer[3, 3], outer[2, 3] - outer[1, 0], 0.0],
            [outer[1, 3] - outer[2, 0], outer[2, 3] + outer[1, 0], 1.0 - outer[1, 1] - outer[2, 2], 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def node_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
    translation = np.asarray(node.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
    rotation = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    scale = np.asarray(node.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
    transform = quaternion_matrix(*rotation)
    transform[:3, :3] = transform[:3, :3] @ np.diag(scale)
    transform[:3, 3] = translation
    return transform


def scene_meshes(document: dict, binary: bytes) -> list[tuple[np.ndarray, np.ndarray]]:
    meshes: list[tuple[np.ndarray, np.ndarray]] = []
    scene = document["scenes"][document.get("scene", 0)]

    def visit(node_index: int, parent_transform: np.ndarray) -> None:
        node = document["nodes"][node_index]
        transform = parent_transform @ node_matrix(node)
        if "mesh" in node:
            for primitive in document["meshes"][node["mesh"]]["primitives"]:
                if int(primitive.get("mode", 4)) != 4:
                    continue
                positions = accessor_array(
                    document, binary, primitive["attributes"]["POSITION"]
                ).astype(np.float64)
                homogeneous = np.column_stack((positions, np.ones(len(positions))))
                transformed = (transform @ homogeneous.T).T[:, :3]
                if "indices" in primitive:
                    indices = accessor_array(
                        document, binary, primitive["indices"]
                    ).reshape(-1)
                else:
                    indices = np.arange(len(transformed), dtype=np.int64)
                triangle_count = len(indices) // 3
                meshes.append((transformed, indices[: triangle_count * 3].reshape(-1, 3)))
        for child in node.get("children", []):
            visit(child, transform)

    for node_index in scene["nodes"]:
        visit(node_index, np.eye(4))
    return meshes


def registered_triangles(
    meshes: list[tuple[np.ndarray, np.ndarray]], carrier_span: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    all_points = np.concatenate([points for points, _ in meshes], axis=0)
    source_lower = np.min(all_points, axis=0)
    source_upper = np.max(all_points, axis=0)
    source_size = source_upper - source_lower
    scale = carrier_span / max(float(source_size[0]), float(source_size[2]))
    source_center = (source_lower + source_upper) * 0.5

    registration = np.array(
        [
            [scale, 0.0, 0.0, -scale * source_center[0]],
            [0.0, 0.0, -scale, scale * source_center[2] + CARRIER_FORWARD_OFFSET],
            [0.0, scale, 0.0, LANDING_CLEARANCE - scale * source_lower[1]],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    registered_meshes: list[np.ndarray] = []
    registered_points: list[np.ndarray] = []
    for points, indices in meshes:
        homogeneous = np.column_stack((points, np.ones(len(points))))
        world_points = (registration @ homogeneous.T).T[:, :3]
        registered_points.append(world_points)
        registered_meshes.append(world_points[indices])
    triangles = np.concatenate(registered_meshes, axis=0)
    points = np.concatenate(registered_points, axis=0)
    return triangles, np.min(points, axis=0), np.max(points, axis=0), scale


def vertical_hits(x: float, y: float, triangles: np.ndarray) -> np.ndarray:
    minimum = np.min(triangles[:, :, :2], axis=1)
    maximum = np.max(triangles[:, :, :2], axis=1)
    candidates = triangles[
        (minimum[:, 0] <= x)
        & (maximum[:, 0] >= x)
        & (minimum[:, 1] <= y)
        & (maximum[:, 1] >= y)
    ]
    if not len(candidates):
        return np.empty(0)
    a, b, c = candidates[:, 0], candidates[:, 1], candidates[:, 2]
    denominator = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (
        c[:, 0] - b[:, 0]
    ) * (a[:, 1] - c[:, 1])
    valid = np.abs(denominator) >= 1.0e-12
    a, b, c, denominator = a[valid], b[valid], c[valid], denominator[valid]
    weight_a = ((b[:, 1] - c[:, 1]) * (x - c[:, 0]) + (c[:, 0] - b[:, 0]) * (y - c[:, 1])) / denominator
    weight_b = ((c[:, 1] - a[:, 1]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (y - c[:, 1])) / denominator
    weight_c = 1.0 - weight_a - weight_b
    inside = np.minimum(np.minimum(weight_a, weight_b), weight_c) >= -1.0e-9
    return (
        weight_a[inside] * a[inside, 2]
        + weight_b[inside] * b[inside, 2]
        + weight_c[inside] * c[inside, 2]
    )


def evenly_spaced(center: float, size: float, count: int) -> np.ndarray:
    if count < 2:
        return np.array([center])
    return np.linspace(center - size / 2.0, center + size / 2.0, count)


def main() -> int:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    if not input_path.is_file():
        print(f"ERROR: missing input asset: {input_path}", file=sys.stderr)
        return 1
    document, binary = load_glb(input_path)
    meshes = scene_meshes(document, binary)
    triangles, lower, upper, scale = registered_triangles(meshes, args.carrier_span)
    xs = evenly_spaced(args.center_x, args.size_x, args.samples_x)
    ys = evenly_spaced(args.center_y, args.size_y, args.samples_y)
    roof_samples: list[float] = []
    print(
        "MAVIC_GEOMETRY_AUDIT "
        f"input={input_path} meshes={len(meshes)} triangles={len(triangles)} "
        f"carrier_scale={scale:.8f} "
        f"bounds_min_m=({lower[0]:.5f},{lower[1]:.5f},{lower[2]:.5f}) "
        f"bounds_max_m=({upper[0]:.5f},{upper[1]:.5f},{upper[2]:.5f})"
    )
    print("highest_surface_z_m_by_xy_grid (rows=y descending, columns=x ascending)")
    print("x_m " + " ".join(f"{x:+.4f}" for x in xs))
    for y in reversed(ys):
        row: list[str] = []
        for x in xs:
            hits = vertical_hits(float(x), float(y), triangles)
            if len(hits):
                highest = float(np.max(hits))
                roof_samples.append(highest)
                row.append(f"{highest:.5f}")
            else:
                row.append("none")
        print(f"y={y:+.4f} " + " ".join(row))
    if not roof_samples:
        print("FOOTPRINT_RESULT: CLEAR (no carrier triangles below the sampled footprint)")
        return 0
    print(
        "FOOTPRINT_RESULT: OCCUPIED "
        f"sampled_max_surface_z_m={max(roof_samples):.5f} "
        f"sampled_min_surface_z_m={min(roof_samples):.5f} "
        f"recommended_external_floor_min_z_m={max(roof_samples) + 0.005:.5f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
