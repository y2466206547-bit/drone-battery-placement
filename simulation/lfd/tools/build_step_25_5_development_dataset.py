#!/usr/bin/env python3
"""Build Step-25.5 development data while leaving confirmatory labels sealed."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import build_step_25_2_dataset as base

RESULTS = ROOT / "results"
PROTOCOL = RESULTS / "step_25_5_remediation_protocol.json"
RUN_MANIFEST = RESULTS / "step_25_5_collection_run_manifest.json"
SAMPLES = RESULTS / "step_25_5_development_samples.jsonl"
DATASET_MANIFEST = RESULTS / "step_25_5_development_dataset_manifest.json"
CONFIRMATORY_SEAL = RESULTS / "step_25_5_confirmatory_raw_seal.json"


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(path)
    return value


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_records(directory: Path) -> list[dict[str, Any]]:
    return [
        {
            "path": path.relative_to(ROOT).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    ]


def main() -> int:
    protocol = load_json(PROTOCOL)
    run_manifest = load_json(RUN_MANIFEST)
    if not run_manifest.get("complete") or len(run_manifest["runs"]) != 12:
        raise RuntimeError("Step-25.5 collection is incomplete")
    if any(
        run["result"] != "SUCCESS"
        or run["unsafe_text_detected"]
        or not run["runtime_present"]
        for run in run_manifest["runs"]
    ):
        raise RuntimeError("Step-25.5 contains a non-successful or unsafe run")
    runs = {run["condition_id"]: run for run in run_manifest["runs"]}
    development = [
        row for row in protocol["conditions"] if row["research_role"] == "development"
    ]
    confirmatory = [
        row for row in protocol["conditions"] if row["research_role"] == "confirmatory"
    ]
    if len(development) != 8 or len(confirmatory) != 4:
        raise RuntimeError("Step-25.5 roles differ")
    samples: list[dict[str, Any]] = []
    condition_records: list[dict[str, Any]] = []
    for condition in development:
        run = runs[condition["condition_id"]]
        runtime_path = ROOT / run["output_directory"] / "step_25_2_runtime.json"
        runtime = load_json(runtime_path)
        application = runtime["visual_preentry_application"]
        if not application["accepted"] or len(runtime["frames"]) != 18:
            raise RuntimeError(f"Invalid development runtime: {condition['condition_id']}")
        condition_samples = [
            base.build_sample(
                condition=condition,
                run=run,
                runtime=runtime,
                frame=frame,
            )
            for frame in runtime["frames"]
        ]
        samples.extend(condition_samples)
        condition_records.append(
            {
                "condition_id": condition["condition_id"],
                "run_id": run["run_id"],
                "sample_count": len(condition_samples),
                "accepted_sample_count": sum(
                    item["expert_target"]["classification"] == "accept"
                    for item in condition_samples
                ),
                "rejected_sample_count": sum(
                    item["expert_target"]["classification"] == "reject"
                    for item in condition_samples
                ),
                "runtime_path": runtime_path.relative_to(ROOT).as_posix(),
                "runtime_sha256": sha256(runtime_path),
                "expert_correction_yz_mm": application[
                    "aggregated_correction_yz_mm"
                ],
            }
        )
    SAMPLES.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in samples),
        encoding="utf-8",
    )
    manifest = {
        "schema": "step_25_5_development_dataset_manifest_v1",
        "date": "2026-08-01",
        "status": "curated_development_only",
        "protocol_sha256": sha256(PROTOCOL),
        "collection_run_manifest_sha256": sha256(RUN_MANIFEST),
        "sample_index_path": SAMPLES.relative_to(ROOT).as_posix(),
        "sample_index_sha256": sha256(SAMPLES),
        "feature_names": base.FEATURE_NAMES,
        "condition_count": len(condition_records),
        "sample_count": len(samples),
        "accepted_sample_count": sum(
            item["expert_target"]["classification"] == "accept" for item in samples
        ),
        "rejected_sample_count": sum(
            item["expert_target"]["classification"] == "reject" for item in samples
        ),
        "conditions": condition_records,
        "old_test_sample_count": 0,
        "confirmatory_sample_count": 0,
        "confirmatory_labels_read_or_indexed": False,
        "truth_isolation": {
            "model_input_is_explicit_allowlist": True,
            "environment_truth_available_to_model": False,
            "condition_and_role_metadata_outside_model_input": True,
        },
        "learned_output_controls_robot": False,
        "video_created": False,
    }
    base.write_json(DATASET_MANIFEST, manifest)

    sealed_conditions = []
    for condition in confirmatory:
        run = runs[condition["condition_id"]]
        directory = ROOT / run["output_directory"]
        records = tree_records(directory)
        sealed_conditions.append(
            {
                "condition_id": condition["condition_id"],
                "run_id": run["run_id"],
                "raw_directory": directory.relative_to(ROOT).as_posix(),
                "file_count": len(records),
                "tree_sha256": hashlib.sha256(
                    "\n".join(
                        f"{item['path']}:{item['size_bytes']}:{item['sha256']}"
                        for item in records
                    ).encode("utf-8")
                ).hexdigest(),
            }
        )
    seal = {
        "schema": "step_25_5_confirmatory_raw_seal_v1",
        "date": "2026-08-01",
        "status": "raw_collected_labels_not_opened_for_model_development",
        "protocol_sha256": sha256(PROTOCOL),
        "collection_run_manifest_sha256": sha256(RUN_MANIFEST),
        "condition_count": len(sealed_conditions),
        "conditions": sealed_conditions,
        "confirmatory_sample_index_created": False,
        "confirmatory_runtime_json_parsed_by_this_builder": False,
        "confirmatory_used_for_training_selection_or_calibration": False,
        "learned_output_controls_robot": False,
        "video_created": False,
    }
    base.write_json(CONFIRMATORY_SEAL, seal)
    print(
        "STEP_25_5_DEVELOPMENT_DATASET: PASS "
        f"({len(samples)} development observations; 4 confirmatory raw trees sealed)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
