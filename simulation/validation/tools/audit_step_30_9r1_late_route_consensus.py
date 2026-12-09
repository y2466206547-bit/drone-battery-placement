#!/usr/bin/env python3
"""Offline packet-level fail-closed audit for Step30.9-R1 consensus."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Callable


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.step_30_9r1_late_route_consensus import localize_multiview_shadow


REFERENCE = (
    ROOT / "results/development_archive/step_28_4_dense_reference_seed_284001/run_001"
)
SOURCE = (
    ROOT
    / "results/development_archive/step_19_16_v2_visible_friction"
    / "nominal_visible_friction/camera"
)
OUTPUT = ROOT / "results/step_30_9r1_offline_fault_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def packet_path(directory: Path, step: int) -> Path:
    return directory / f"old_battery_approach_stream_{step:04d}_sensor_frame.json"


def mutate_packet(path: Path, mutate: Callable[[dict], None]) -> None:
    packet = json.loads(path.read_text(encoding="utf-8"))
    mutate(packet)
    path.write_text(json.dumps(packet, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def evaluate(directory: Path) -> dict:
    try:
        result, _ = localize_multiview_shadow(
            REFERENCE,
            directory,
            enable_step_24_3_bay_datum_estimate=True,
        )
    except (FileNotFoundError, KeyError, TypeError, ValueError) as exc:
        return {
            "accepted": False,
            "accepted_labels": [],
            "rejection_reasons": ["exception_fail_closed"],
            "gates": {},
            "exception": f"{type(exc).__name__}: {exc}",
        }
    evidence = result["step_30_9r1_late_route_consensus"]
    return {
        "accepted": evidence["accepted"],
        "accepted_labels": evidence["accepted_labels"],
        "rejection_reasons": [
            name for name, passed in evidence["gates"].items() if not passed
        ],
        "gates": evidence["gates"],
    }


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step30.9-R1 offline audit")
    source_hashes = {
        path.name: sha256(path)
        for path in sorted(SOURCE.glob("old_battery_*_sensor_frame.json"))
    }
    rows = []
    with tempfile.TemporaryDirectory(prefix="step30_9r1_fault_") as temporary:
        root = Path(temporary)
        for case_id in (
            "nominal",
            "missing_late_frame",
            "duplicate_rgb",
            "nonmonotonic_timestamp",
            "insufficient_quality",
        ):
            directory = root / case_id
            directory.mkdir()
            for source in SOURCE.glob("old_battery_*_sensor_frame.json"):
                shutil.copy2(source, directory / source.name)
            if case_id == "missing_late_frame":
                packet_path(directory, 250).unlink()
            elif case_id == "duplicate_rgb":
                source_packet = json.loads(packet_path(directory, 220).read_text(encoding="utf-8"))
                mutate_packet(
                    packet_path(directory, 230),
                    lambda packet: packet.update(
                        rgb_path=source_packet["rgb_path"],
                        rgb_sha256=source_packet["rgb_sha256"],
                    ),
                )
            elif case_id == "nonmonotonic_timestamp":
                first = json.loads(packet_path(directory, 220).read_text(encoding="utf-8"))
                mutate_packet(
                    packet_path(directory, 240),
                    lambda packet: packet.update(
                        captured_unix_s=float(first["captured_unix_s"]) - 0.001
                    ),
                )
            elif case_id == "insufficient_quality":
                for step in (220, 230, 240):
                    mutate_packet(
                        packet_path(directory, step),
                        lambda packet: packet.update(
                            intrinsics_px=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
                        ),
                    )
            row = {"case_id": case_id, **evaluate(directory)}
            row["expected_acceptance"] = case_id == "nominal"
            row["passed"] = row["accepted"] == row["expected_acceptance"]
            rows.append(row)
    source_unchanged = all(
        sha256(SOURCE / name) == digest for name, digest in source_hashes.items()
    )
    passed = all(row["passed"] for row in rows) and source_unchanged
    payload = {
        "schema": "step_30_9r1_offline_fault_audit_v1",
        "date": "2026-08-25",
        "classification": "packet_level_unit_audit_not_full_isaac_performance_evidence",
        "source": SOURCE.relative_to(ROOT).as_posix(),
        "source_modified": not source_unchanged,
        "temporary_mutations_retained": False,
        "rows": rows,
        "passed": passed,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"STEP_30_9R1_OFFLINE_FAULT_AUDIT: {'PASS' if passed else 'FAIL'} "
        f"({sum(row['passed'] for row in rows)}/{len(rows)}, source_unchanged={source_unchanged})"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
