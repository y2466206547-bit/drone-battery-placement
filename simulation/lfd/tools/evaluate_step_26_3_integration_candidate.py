#!/usr/bin/env python3
"""Audit the default-off Step-26 integration candidate before GPU motion."""

from __future__ import annotations

import ast
import difflib
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from steps.experiments.step_26_2_limited_preentry_arbiter import (
    arbitrate_limited_preentry,
)
from tools.step_26_3_runtime_limited_control import (
    infer_runtime_records,
    load_frozen_limited_model,
    sha256,
)


RESULTS = ROOT / "results"
ROOT_CONTROLLER = ROOT / "pick_place_ik.py"
FROZEN_STAGE = ROOT / "steps/stage_07_eye_in_hand_visual_preentry.py"
FROZEN_24_4 = ROOT / "steps/experiments/step_24_4_precontact_damped_ik_candidate.py"
CANDIDATE = ROOT / "steps/experiments/step_26_3_limited_learned_preentry_candidate.py"
MODEL = RESULTS / "step_25_5_remediated_behavior_cloning_model.json"
RUN_MANIFEST = RESULTS / "step_25_5_collection_run_manifest.json"
CONFIRMATORY_PREDICTIONS = RESULTS / "step_25_5_confirmatory_predictions.jsonl"
OUTPUT = RESULTS / "step_26_3_integration_candidate_evaluation.json"
FROZEN_HASH = "5f9f2987555683c049aa7f82166ed8b7fcc44976e00e76c1d7a02aa857600e92"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def uppercase_constants(source: str) -> dict[str, str]:
    tree = ast.parse(source)
    values: dict[str, str] = {}
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        value = node.value
        for target in targets:
            if isinstance(target, ast.Name) and target.id.isupper():
                values[target.id] = ast.dump(value, include_attributes=False)
    return values


def main() -> int:
    checks: list[str] = []

    def require(value: bool, name: str) -> None:
        if not value:
            raise AssertionError(name)
        checks.append(name)

    frozen_source = FROZEN_STAGE.read_text(encoding="utf-8")
    candidate_source = ROOT_CONTROLLER.read_text(encoding="utf-8")
    require(ROOT_CONTROLLER.read_bytes() == CANDIDATE.read_bytes(), "root_matches_candidate")
    require(sha256(FROZEN_STAGE) == sha256(FROZEN_24_4) == FROZEN_HASH, "frozen_stage_unchanged")
    require(sha256(ROOT_CONTROLLER) != FROZEN_HASH, "candidate_is_new_checkpoint")
    require("--enable-limited-learned-preentry-control" in candidate_source, "explicit_flag")
    require("action=\"store_true\"" in candidate_source, "default_off")
    require("requires the accepted" in candidate_source, "analytical_pipeline_required")
    require("prepare_limited_learned_preentry_correction" in candidate_source, "runtime_bridge")
    require("arbitrate_limited_preentry" in candidate_source, "supervisory_arbiter")
    require("shared_upstream_abort" in candidate_source, "shared_abort")
    require("disabled_before_force_insert" in candidate_source, "contact_disable_attestation")
    require("learned_control_event_count\") != 1" in candidate_source, "one_event_final_gate")
    require("learned_output_controls_robot" in candidate_source, "control_authority_recorded")

    frozen_constants = uppercase_constants(frozen_source)
    candidate_constants = uppercase_constants(candidate_source)
    require(set(frozen_constants) <= set(candidate_constants), "all_frozen_constants_present")
    require(
        all(candidate_constants[name] == value for name, value in frozen_constants.items()),
        "all_frozen_constant_values_unchanged",
    )
    diff = list(
        difflib.unified_diff(
            frozen_source.splitlines(),
            candidate_source.splitlines(),
            lineterm="",
        )
    )
    deletions = [line for line in diff if line.startswith("-") and not line.startswith("---")]
    require(deletions == ['-                    "  live visual input disabled before contact; "'], "only_log_text_deleted")
    forbidden_added = (
        "FORCE_MAX",
        "CLEARANCE",
        '"force_insert_new",',
        '"pre_entry_align_new",',
        "self.sequence =",
        "BATTERY_BAY_GUIDE_ENTRY_X =",
    )
    added = [line[1:] for line in diff if line.startswith("+") and not line.startswith("+++")]
    require(not any(token in line for token in forbidden_added for line in added), "no_safety_or_state_addition")

    model = load_frozen_limited_model(MODEL)
    run_manifest = load_json(RUN_MANIFEST)
    sample_rows = [
        json.loads(line)
        for line in (RESULTS / "step_25_5_confirmatory_samples.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sample_sequence = {row["sample_id"]: int(row["group_metadata_not_model_input"]["sequence_id"]) for row in sample_rows}
    formal_by_condition_sequence = {}
    for line in CONFIRMATORY_PREDICTIONS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            formal_by_condition_sequence[(row["condition_id"], sample_sequence[row["sample_id"]])] = row
    runs = [row for row in run_manifest["runs"] if row["research_role"] == "confirmatory"]
    require(len(runs) == 4, "four_runtime_conditions")
    authorizations = []
    inference_count = 0
    for run in sorted(runs, key=lambda row: row["condition_id"]):
        runtime = load_json(ROOT / run["output_directory"] / "step_25_2_runtime.json")
        inferred = infer_runtime_records(model, runtime["frames"])
        inference_count += len(inferred)
        for row in inferred:
            expected = formal_by_condition_sequence[(run["condition_id"], row["sequence_id"])]["formal_inference"]
            require(row["inference"] == expected, f"runtime_inference_{run['condition_id']}_{row['sequence_id']}")
        application = runtime["visual_preentry_application"]
        decision = arbitrate_limited_preentry(
            analytical_accepted=application["accepted"],
            analytical_correction_yz_mm=application["aggregated_correction_yz_mm"],
            consensus_inlier_sequence_ids=application["consensus_inlier_sequence_ids"],
            frame_inferences=inferred,
            integration_enabled=True,
        )
        require(decision["learned_authority_granted"], f"authorization_{run['condition_id']}")
        require(decision["learned_control_event_count"] == 1, f"one_event_{run['condition_id']}")
        require(decision["learned_output_controls_robot"], f"control_enabled_{run['condition_id']}")
        require(decision["world_x_control_mm"] == 0.0, f"zero_x_{run['condition_id']}")
        require(not decision["rotation_control"] and not decision["contact_phase_control"], f"no_rotation_contact_{run['condition_id']}")
        authorizations.append(decision)
    require(inference_count == 72, "all_72_runtime_inferences")
    require(len(authorizations) == 4, "four_authorizations")

    result = {
        "schema": "step_26_3_integration_candidate_evaluation_v1",
        "date": "2026-08-01",
        "result": "PASS",
        "check_count": len(checks),
        "runtime_inference_count": inference_count,
        "offline_integration_authorizations": len(authorizations),
        "candidate_sha256": sha256(CANDIDATE),
        "root_sha256": sha256(ROOT_CONTROLLER),
        "frozen_stage_7_sha256": sha256(FROZEN_STAGE),
        "explicit_opt_in_default": False,
        "gpu_motion_executed": False,
        "learned_output_controlled_robot_in_this_evaluation": False,
        "next_gate": "run_four_condition_analytical_vs_limited_learned_gpu_pilot",
        "video_created": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        "STEP_26_3_INTEGRATION_CANDIDATE: PASS "
        f"({len(checks)} checks, 72 runtime inferences, 4/4 offline control authorizations, GPU motion 0)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
