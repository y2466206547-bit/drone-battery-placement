#!/usr/bin/env python3
"""Split and reduce the official Parrot ANAFI Ai STEP assembly.

This offline asset-preparation tool is not imported by the battery-swap
controller.  It requires ``cadquery-ocp``, ``numpy`` and ``vtk``.  It locates
the factory ``ANA2_BATTERY_ASSY`` at the root assembly, exports that component
separately, excludes it from the empty-airframe mesh, merges coincident CAD
face vertices, and creates visual and collision-review PLY meshes.

The resulting PLY files are converted to GLB with Assimp and then to USD with
``convert_external_asset_to_usd.py``.  Keeping this separation step in source
control makes the official-CAD derivation reproducible without storing the
468 MB STEP file in the project.
"""

from __future__ import annotations

import argparse
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import vtk
from OCP.BRep import BRep_Tool
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label, TDF_LabelSequence
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.XCAFDoc import XCAFDoc_DocumentTool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", type=Path, help="Official ANAFI Ai STEP file")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--battery-token", default="ANA2_BATTERY_ASSY")
    parser.add_argument("--body-visual-faces", type=int, default=220_000)
    parser.add_argument("--body-collision-faces", type=int, default=30_000)
    parser.add_argument("--battery-visual-faces", type=int, default=70_000)
    return parser.parse_args()


def label_name(label: TDF_Label) -> str:
    attribute = TDataStd_Name()
    if label.FindAttribute(TDataStd_Name.GetID_s(), attribute):
        return attribute.Get().ToExtString()
    return ""


def mesh_to_arrays(
    shape: object,
    scale: float = 0.001,
    deflection_mm: float = 0.35,
) -> tuple[np.ndarray, np.ndarray, int]:
    mesher = BRepMesh_IncrementalMesh(
        shape, deflection_mm, False, math.radians(20.0), True
    )
    mesher.Perform()
    vertex_chunks: list[np.ndarray] = []
    face_chunks: list[np.ndarray] = []
    vertex_offset = 0
    cad_face_count = 0
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = TopoDS.Face_s(explorer.Current())
        location = TopLoc_Location()
        triangulation = BRep_Tool.Triangulation_s(face, location)
        if triangulation is not None:
            transform = location.Transformation()
            points = np.empty((triangulation.NbNodes(), 3), dtype=np.float32)
            for index in range(1, triangulation.NbNodes() + 1):
                point = triangulation.Node(index).Transformed(transform)
                points[index - 1] = (
                    point.X() * scale,
                    point.Y() * scale,
                    point.Z() * scale,
                )
            triangles = np.empty((triangulation.NbTriangles(), 3), dtype=np.int32)
            reverse = face.Orientation() == TopAbs_REVERSED
            for index in range(1, triangulation.NbTriangles() + 1):
                a, b, c = triangulation.Triangle(index).Get()
                if reverse:
                    b, c = c, b
                triangles[index - 1] = (
                    a - 1 + vertex_offset,
                    b - 1 + vertex_offset,
                    c - 1 + vertex_offset,
                )
            vertex_chunks.append(points)
            face_chunks.append(triangles)
            vertex_offset += len(points)
            cad_face_count += 1
        explorer.Next()
    if not vertex_chunks:
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.int32), 0
    return np.concatenate(vertex_chunks), np.concatenate(face_chunks), cad_face_count


def combine_meshes(
    meshes: list[tuple[np.ndarray, np.ndarray, int]],
) -> tuple[np.ndarray, np.ndarray]:
    vertices: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    offset = 0
    for mesh_vertices, mesh_faces, _ in meshes:
        if not len(mesh_vertices):
            continue
        vertices.append(mesh_vertices)
        faces.append(mesh_faces + offset)
        offset += len(mesh_vertices)
    if not vertices:
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.int32)
    return np.concatenate(vertices), np.concatenate(faces)


def shape_has_faces(shape: object) -> bool:
    return TopExp_Explorer(shape, TopAbs_FACE).More()


def resolve_component_mesh(
    tool: object,
    component: TDF_Label,
    parent_location: TopLoc_Location | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    if parent_location is None:
        parent_location = TopLoc_Location()
    local_shape = tool.GetShape_s(component)
    global_location = parent_location.Multiplied(local_shape.Location())
    global_shape = local_shape.Located(global_location)
    if shape_has_faces(global_shape):
        direct_mesh = mesh_to_arrays(global_shape)
        if len(direct_mesh[0]):
            return direct_mesh

    referred = TDF_Label()
    if not tool.GetReferredShape_s(component, referred):
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.int32), 0
    children = TDF_LabelSequence()
    if not tool.GetComponents_s(referred, children, False):
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.int32), 0
    nested = [
        resolve_component_mesh(tool, children.Value(index), global_location)
        for index in range(1, children.Length() + 1)
    ]
    vertices, faces = combine_meshes(nested)
    return vertices, faces, sum(item[2] for item in nested)


def write_binary_ply(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(vertices)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        f"element face {len(faces)}\n"
        "property list uchar int vertex_indices\nend_header\n"
    ).encode("ascii")
    face_dtype = np.dtype([("count", "u1"), ("indices", "<i4", (3,))])
    face_data = np.empty(len(faces), dtype=face_dtype)
    face_data["count"] = 3
    face_data["indices"] = faces
    with path.open("wb") as stream:
        stream.write(header)
        vertices.astype("<f4", copy=False).tofile(stream)
        face_data.tofile(stream)


def decimate(source: Path, output: Path, target_faces: int) -> None:
    reader = vtk.vtkPLYReader()
    reader.SetFileName(str(source))
    triangle_filter = vtk.vtkTriangleFilter()
    triangle_filter.SetInputConnection(reader.GetOutputPort())
    cleaner = vtk.vtkCleanPolyData()
    cleaner.SetInputConnection(triangle_filter.GetOutputPort())
    cleaner.PointMergingOn()
    cleaner.ToleranceIsAbsoluteOn()
    cleaner.SetAbsoluteTolerance(1.0e-7)
    cleaner.Update()
    source_mesh = cleaner.GetOutput()
    if source_mesh.GetNumberOfCells() > target_faces:
        reducer = vtk.vtkQuadricDecimation()
        reducer.SetInputConnection(cleaner.GetOutputPort())
        reducer.SetTargetReduction(1.0 - target_faces / source_mesh.GetNumberOfCells())
        reducer.VolumePreservationOn()
        reducer.Update()
        result = reducer.GetOutput()
    else:
        result = source_mesh
    writer = vtk.vtkPLYWriter()
    writer.SetFileName(str(output))
    writer.SetFileTypeToBinary()
    writer.SetInputData(result)
    if not writer.Write():
        raise RuntimeError(f"Failed to write {output}")
    print(
        "PREPARED_MESH "
        f"path={output} faces={result.GetNumberOfCells()} "
        f"points={result.GetNumberOfPoints()} bytes={os.path.getsize(output)}"
    )


def prepare(args: argparse.Namespace) -> None:
    step_path = args.step.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not step_path.is_file():
        raise FileNotFoundError(step_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    document = TDocStd_Document(TCollection_ExtendedString("anafi-ai-preparation"))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    if not reader.ReadFile(str(step_path)) or not reader.Transfer(document):
        raise RuntimeError(f"Unable to transfer STEP assembly: {step_path}")

    tool = XCAFDoc_DocumentTool.ShapeTool_s(document.Main())
    roots = TDF_LabelSequence()
    tool.GetFreeShapes(roots)
    if roots.Length() != 1:
        raise RuntimeError(f"Expected one root assembly, found {roots.Length()}")
    components = TDF_LabelSequence()
    tool.GetComponents_s(roots.Value(1), components, False)

    body_meshes: list[tuple[np.ndarray, np.ndarray, int]] = []
    battery_mesh: tuple[np.ndarray, np.ndarray, int] | None = None
    for index in range(1, components.Length() + 1):
        component = components.Value(index)
        referred = TDF_Label()
        name = label_name(component)
        if tool.GetReferredShape_s(component, referred):
            name = label_name(referred)
        mesh = resolve_component_mesh(tool, component)
        print(
            f"ROOT_COMPONENT index={index} name={name!r} "
            f"vertices={len(mesh[0])} faces={len(mesh[1])}"
        )
        if args.battery_token.upper() in name.upper():
            battery_mesh = mesh
        else:
            body_meshes.append(mesh)
    if battery_mesh is None or not len(battery_mesh[0]):
        raise RuntimeError(f"Battery component {args.battery_token!r} was not resolved")
    body_vertices, body_faces = combine_meshes(body_meshes)

    with tempfile.TemporaryDirectory(prefix="anafi-ai-step-") as temporary:
        temporary_dir = Path(temporary)
        body_full = temporary_dir / "body_full.ply"
        battery_full = temporary_dir / "battery_full.ply"
        write_binary_ply(body_full, body_vertices, body_faces)
        write_binary_ply(battery_full, battery_mesh[0], battery_mesh[1])
        decimate(body_full, output_dir / "anafi_ai_body_empty_visual.ply", args.body_visual_faces)
        decimate(body_full, output_dir / "anafi_ai_body_empty_collision.ply", args.body_collision_faces)
        decimate(battery_full, output_dir / "anafi_ai_battery_visual.ply", args.battery_visual_faces)


if __name__ == "__main__":
    prepare(parse_args())
