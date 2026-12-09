#!/usr/bin/env python3
"""Export and verify the classified simulation source tree; restore legacy paths for execution."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
import io
import json
from pathlib import Path, PurePosixPath
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "code-index.tsv"
LEGACY = Path("仿真/.runtime")
HISTORY = Path("results/development_archive")
ASSET_TOOLS = set("""
    audit_anafi_ai_swap_workcell audit_gripper_proxy_inertia audit_mavic_geometry
    audit_rizon4_joint_drives build_anafi_ai_body_collision_cutout
    build_anafi_ai_separable_candidate build_mavic_vertical_swap_candidate
    build_robotiq_2f85_expanded_urdf convert_external_asset_to_usd
    inspect_isaac_asset inspect_usd normalize_glb_textures
    prepare_parrot_anafi_ai_step_asset render_usd_preview
""".split())
CONTROL_TOOLS = {"analyze_axial_force_trace", "reversible_joint_path", "run_perturbation_batch"}
PROJECT_ONLY = set("""
    audit_air3s_gripper_proxy_v0 audit_conference_paper_v1_manifest
    audit_conference_paper_v1 audit_current_project_sync audit_document_roles
    audit_real_robot_preparation build_air3s_gripper_proxy_v0
    build_conference_paper_v1_contract build_conference_paper_v1_manifest
    control_robotiq_2f probe_flexiv_status probe_robotiq_2f_status
""".split())
AUDIT_ONLY_FIELDS = ("repository_path", "runtime_path", "project_path", "sha256")
PROTOCOL = re.compile(r"step_(\d+)_.*(?:protocol(?:_v\d+)?|ai_method_contract)\.json$")
EXTRA_CONFIG = {"step_30_5_training_domain_normalization.json", "step_31_7_paper_evidence_contract.json"}


@dataclass(frozen=True, order=True)
class Entry:
    repository_path: str
    runtime_path: str
    project_path: str
    sha256: str


def group(name: str) -> str:
    if name in ASSET_TOOLS:
        return "asset_tools"
    if name in CONTROL_TOOLS:
        return "control"
    stage = re.match(r"stage_(\d+)_", name)
    if stage:
        return "control" if int(stage[1]) <= 6 else "vision"
    step = re.search(r"(?:^|_)step_(\d+)(?:_(\d+))?", name)
    if not step:
        raise ValueError(f"Unclassified simulation script: {name}")
    main, sub = int(step[1]), int(step[2] or 0)
    if main <= 20:
        return "control"
    if main <= 24 or main == 28:
        return "vision"
    if main in {25, 26} or (main == 30 and sub in {3, 4}):
        return "lfd"
    if main in {27, 29} or (main == 30 and sub >= 8) or (main == 31 and sub == 7):
        return "validation"
    if main == 30:
        if sub == 2:
            return "reinforcement_learning/environment"
        if sub in {5, 6}:
            return "reinforcement_learning/sac"
        if sub == 7:
            return "reinforcement_learning/isaac_integration"
        return "reinforcement_learning/contract"
    if main == 31:
        return "reinforcement_learning/qdr"
    raise ValueError(f"Unclassified simulation script: {name}")


def digest(data: bytes) -> str:
    return sha256(data).hexdigest()


def files(project: Path) -> list[Entry]:
    base = project / LEGACY
    if not (base / "pick_place_ik.py").is_file() or not (base / "tools").is_dir():
        raise ValueError("Specify the original drone_battery_swap_sim directory")
    result: list[Entry] = []

    def add(source: Path, dest: Path, runtime: Path) -> None:
        if source.is_symlink() or not source.resolve().is_relative_to(project):
            raise ValueError(f"Source leaves project or is a symlink: {source}")
        result.append(Entry(dest.as_posix(), runtime.as_posix(),
                            source.relative_to(project).as_posix(), digest(source.read_bytes())))

    add(base / "pick_place_ik.py", Path("control/pick_place_ik.py"), Path("pick_place_ik.py"))
    for section in ("steps", "tools"):
        for source in sorted((base / section).rglob("*.py")):
            relative = source.relative_to(base)
            if source.stem in PROJECT_ONLY:
                continue
            if "legacy" in relative.parts:
                dest = Path("history/legacy") / source.name
            else:
                dest = Path(group(source.stem)) / relative
            add(source, dest, relative)
    for source in sorted((project / HISTORY).rglob("*.py")):
        relative = source.relative_to(project)
        add(source, Path("history/development_archive") / relative.relative_to(HISTORY), relative)
    for source in sorted((project / "results").glob("step_*.json")):
        match = PROTOCOL.fullmatch(source.name)
        if source.name in EXTRA_CONFIG or (match and 14 <= int(match[1]) <= 31):
            add(source, Path(group(source.stem)) / "protocols" / source.name,
                source.relative_to(project))
    return sorted(result)


def safe_relative(raw: str) -> PurePosixPath:
    path = PurePosixPath(raw)
    if not raw or path == PurePosixPath(".") or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Invalid indexed path: {raw}")
    return path


def validate_entries(entries: list[Entry]) -> None:
    if not entries or entries != sorted(entries):
        raise ValueError("Missing or unsorted index")
    for field in AUDIT_ONLY_FIELDS[:3]:
        paths = [getattr(entry, field) for entry in entries]
        if len(paths) != len(set(paths)):
            raise ValueError(f"Duplicate paths in {field}")
        for path in paths:
            safe_relative(path)


def read_entries() -> list[Entry]:
    with INDEX.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != list(AUDIT_ONLY_FIELDS):
            raise ValueError("Invalid index header")
        entries = [Entry(**row) for row in reader]
    validate_entries(entries)
    return entries


def payload(entry: Entry) -> bytes:
    path = ROOT / entry.repository_path
    if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
        raise ValueError(f"Invalid destination: {path}")
    data = path.read_bytes()
    if digest(data) != entry.sha256:
        raise ValueError(f"Hash mismatch: {entry.repository_path}")
    return data


def indexed_roots(entries: list[Entry]) -> set[str]:
    return {safe_relative(entry.repository_path).parts[0] for entry in entries}


def ensure_inventory(entries: list[Entry]) -> None:
    expected = {entry.repository_path for entry in entries}
    actual = {path.relative_to(ROOT).as_posix() for directory in indexed_roots(entries)
              for path in (ROOT / directory).rglob("*") if path.suffix in {".py", ".json"}}
    if actual != expected:
        raise ValueError(f"Unindexed: {sorted(actual - expected)}; missing: {sorted(expected - actual)}")


def export(project: Path) -> None:
    entries = files(project)
    validate_entries(entries)
    previous = {e.repository_path: e for e in read_entries()} if INDEX.exists() else {}
    current = {e.repository_path: e for e in entries}
    if stale := previous.keys() - current.keys():
        raise ValueError(f"Review stale paths before exporting: {sorted(stale)}")
    for entry in entries:
        target = ROOT / entry.repository_path
        if target.is_symlink() or not target.resolve().is_relative_to(ROOT):
            raise ValueError(f"Invalid destination: {target}")
        if target.exists() and digest(target.read_bytes()) not in {
            entry.sha256, previous.get(entry.repository_path, entry).sha256,
        }:
            raise ValueError(f"Local changes would be overwritten: {target}")
    for entry in entries:
        target = ROOT / entry.repository_path
        data = (project / entry.project_path).read_bytes()
        if digest(data) != entry.sha256:
            raise ValueError(f"Source changed during export: {entry.project_path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or target.read_bytes() != data:
            target.write_bytes(data)
    ensure_inventory(entries)
    out = io.StringIO()
    writer = csv.writer(out, delimiter="\t", lineterminator="\n")
    writer.writerow(AUDIT_ONLY_FIELDS)
    for entry in entries:
        writer.writerow([getattr(entry, field) for field in AUDIT_ONLY_FIELDS])
    INDEX.write_text(out.getvalue(), encoding="utf-8")
    print(f"Exported {len(entries)} files")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("export").add_argument("project", type=Path)
    commands.add_parser("check").add_argument("--project", type=Path)
    commands.add_parser("materialize").add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.command == "export":
        export(args.project.resolve())
        return 0
    entries = read_entries()
    ensure_inventory(entries)
    for entry in entries:
        data = payload(entry)
        if entry.repository_path.endswith(".py"):
            compile(data, entry.repository_path, "exec")
        else:
            json.loads(data)
    if args.command == "check":
        if args.project and entries != files(args.project.resolve()):
            raise ValueError("Export differs from the original project; run export and review the diff")
        print(f"OK: {len(entries)} indexed files, SHA-256, syntax, and inventory verified")
    else:
        dst = args.destination.resolve()
        dst.mkdir(parents=True, exist_ok=False)
        for entry in entries:
            target = dst / entry.runtime_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload(entry))
        print(f"Restored {len(entries)} files to {dst}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, SyntaxError) as exc:
        sys.exit(str(exc))
