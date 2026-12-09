#!/usr/bin/env python3
"""Audit Step-25.5 development data and the unopened confirmatory raw seal."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SAMPLES = RESULTS / "step_25_5_development_samples.jsonl"
MANIFEST = RESULTS / "step_25_5_development_dataset_manifest.json"
SEAL = RESULTS / "step_25_5_confirmatory_raw_seal.json"
RUNS = RESULTS / "step_25_5_collection_run_manifest.json"
OUTPUT = RESULTS / "step_25_5_development_dataset_evaluation.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    checks: list[str] = []

    def require(value: bool, name: str) -> None:
        if not value:
            raise AssertionError(name)
        checks.append(name)

    manifest = load_json(MANIFEST)
    seal = load_json(SEAL)
    runs = load_json(RUNS)
    samples = [
        json.loads(line)
        for line in SAMPLES.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    require(runs["complete"] and len(runs["runs"]) == 12, "twelve_complete_runs")
    for run in runs["runs"]:
        require(run["result"] == "SUCCESS", f"success_{run['condition_id']}")
        require(not run["unsafe_text_detected"], f"safe_{run['condition_id']}")
        require(run["runtime_present"], f"runtime_{run['condition_id']}")
    require(manifest["condition_count"] == 8, "eight_development_conditions")
    require(manifest["sample_count"] == len(samples) == 144, "development_sample_count")
    require(len({row["sample_id"] for row in samples}) == 144, "unique_sample_ids")
    require(manifest["sample_index_sha256"] == sha256(SAMPLES), "sample_index_hash")
    require(manifest["old_test_sample_count"] == 0, "old_test_excluded")
    require(manifest["confirmatory_sample_count"] == 0, "confirmatory_excluded")
    require(not manifest["confirmatory_labels_read_or_indexed"], "confirmatory_labels_unread")
    condition_ids = {
        row["group_metadata_not_model_input"]["condition_id"] for row in samples
    }
    require(
        condition_ids
        == {
            item["condition_id"] for item in manifest["conditions"]
        },
        "development_condition_ids",
    )
    require(all(value.startswith("development_") for value in condition_ids), "development_only")
    asset_checks = 0
    for row in samples:
        require(
            row["safety_attestation"]["learned_output_controls_robot"] is False
            and row["safety_attestation"]["environment_truth_available_to_model"] is False,
            f"isolation_{row['sample_id']}",
        )
        for key, hash_key in (("rgb_path", "rgb_sha256"), ("depth_mm_path", "depth_sha256")):
            path = ROOT / row["model_input"][key]
            require(path.is_file(), f"asset_{row['sample_id']}_{key}")
            require(sha256(path) == row["model_input"][hash_key], f"hash_{row['sample_id']}_{key}")
            asset_checks += 1
    require(seal["condition_count"] == 4, "four_confirmatory_conditions")
    require(not seal["confirmatory_sample_index_created"], "no_confirmatory_index")
    require(not seal["confirmatory_runtime_json_parsed_by_this_builder"], "confirmatory_runtime_unparsed")
    require(
        not seal["confirmatory_used_for_training_selection_or_calibration"],
        "confirmatory_not_used",
    )
    require(
        not (RESULTS / "step_25_5_confirmatory_samples.jsonl").exists(),
        "confirmatory_sample_file_absent",
    )
    result = {
        "schema": "step_25_5_development_dataset_evaluation_v1",
        "date": "2026-08-01",
        "result": "PASS",
        "check_count": len(checks),
        "asset_check_count": asset_checks,
        "development_condition_count": 8,
        "development_sample_count": 144,
        "accepted_sample_count": manifest["accepted_sample_count"],
        "rejected_sample_count": manifest["rejected_sample_count"],
        "confirmatory_condition_count": 4,
        "confirmatory_labels_opened": False,
        "old_test_reused": False,
        "unsafe_run_count": 0,
        "learned_output_controls_robot": False,
        "video_created": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        "STEP_25_5_DEVELOPMENT_DATASET_EVALUATION: PASS "
        f"({len(checks)} checks, {asset_checks} assets, confirmatory unopened)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
