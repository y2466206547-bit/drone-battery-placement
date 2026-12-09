#!/usr/bin/env python3
"""Collect the frozen Step-25.5 development and confirmatory conditions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from steps.experiments import step_25_2_lfd_dataset_collection as base


RESULTS = ROOT / "results"
PROTOCOL = RESULTS / "step_25_5_remediation_protocol.json"
DEFAULT_RAW_ROOT = RESULTS / "step_25_5_dataset_raw"
DEFAULT_MANIFEST = RESULTS / "step_25_5_collection_run_manifest.json"


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(path)
    return value


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--max-steps", type=int, default=40000)
    parser.add_argument("--timeout-s", type=int, default=300)
    parser.add_argument("--only", action="append", default=[])
    parser.add_argument("--prepare-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    protocol = load_json(PROTOCOL)
    rows = protocol["conditions"]
    if len(rows) != 12:
        raise RuntimeError("Step-25.5 protocol must contain 12 conditions")
    if args.only:
        selected = set(args.only)
        unknown = selected - {row["condition_id"] for row in rows}
        if unknown:
            raise RuntimeError(f"Unknown condition IDs: {sorted(unknown)}")
        rows = [row for row in rows if row["condition_id"] in selected]
    if args.prepare_only:
        print(
            "STEP_25_5_COLLECTION_PREPARE: PASS "
            f"({len(rows)} selected conditions; no simulation launched)"
        )
        return 0
    if args.raw_root.exists() or args.manifest.exists():
        raise FileExistsError(
            "Refusing to overwrite an existing Step-25.5 raw root or manifest"
        )
    manifest: dict[str, Any] = {
        "schema": "step_25_5_collection_run_manifest_v1",
        "date": "2026-08-01",
        "protocol_path": PROTOCOL.relative_to(ROOT).as_posix(),
        "protocol_sha256": base.sha256(PROTOCOL),
        "expert_sha256": base.sha256(ROOT / "pick_place_ik.py"),
        "selected_condition_ids": [row["condition_id"] for row in rows],
        "development_condition_count": sum(
            row["research_role"] == "development" for row in rows
        ),
        "confirmatory_condition_count": sum(
            row["research_role"] == "confirmatory" for row in rows
        ),
        "runs": [],
        "complete": False,
        "confirmatory_labels_used_for_model_development": False,
        "learned_output_controls_robot": False,
        "video_created": False,
    }
    write_json(args.manifest, manifest)
    for index, row in enumerate(rows, start=1):
        print(
            f"[{index}/{len(rows)}] {row['condition_id']} "
            f"role={row['research_role']} seed={row['seed']}",
            flush=True,
        )
        result = base.run_case(
            row,
            raw_root=args.raw_root,
            max_steps=args.max_steps,
            timeout_s=args.timeout_s,
        )
        result["research_role"] = row["research_role"]
        manifest["runs"].append(result)
        write_json(args.manifest, manifest)
        print(
            f"  result={result['result']} elapsed={result['elapsed_s']:.1f}s "
            f"runtime={result['runtime_present']} "
            f"unsafe_text={result['unsafe_text_detected']}",
            flush=True,
        )
    manifest["complete"] = len(manifest["runs"]) == len(rows)
    write_json(args.manifest, manifest)
    review = [
        run
        for run in manifest["runs"]
        if run["timed_out"]
        or run["return_code"] not in (0, 1)
        or run["result"] == "MISSING"
        or run["unsafe_text_detected"]
    ]
    print(
        "STEP_25_5_COLLECTION: "
        + (
            f"PASS ({len(rows)} safe executions)"
            if not review
            else f"REVIEW ({len(review)} executions)"
        )
    )
    return 0 if not review else 1


if __name__ == "__main__":
    raise SystemExit(main())
