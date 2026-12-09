#!/usr/bin/env python3
"""Execute the authorized Step-30.6 paired shared-sealed evaluation exactly once."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from steps.step_30_5_safe_residual_sac import load_sac_actor  # noqa: E402
from steps.step_30_5_sac_evaluation import run_supported_episode  # noqa: E402

PROTOCOL = ROOT / "results/step_30_6_shared_sealed_protocol.json"
PREOPEN = ROOT / "results/step_30_6_shared_sealed_preopen_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def summarize(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    decisions = sum(int(row["decision_count"]) for row in episodes)
    learned = sum(int(row["learned_decision_count"]) for row in episodes)
    successes = [row for row in episodes if row["success"]]
    return {
        "success_count": len(successes),
        "condition_count": len(episodes),
        "success_rate": len(successes) / len(episodes),
        "unsafe_event_count": sum(bool(row["unsafe_event"]) for row in episodes),
        "total_decision_count": decisions,
        "learned_decision_count": learned,
        "learned_authority_fraction": learned / max(1, decisions),
        "median_success_decisions": float(np.median([row["decision_count"] for row in successes])) if successes else None,
        "p95_success_decisions": float(np.quantile([row["decision_count"] for row in successes], 0.95)) if successes else None,
        "maximum_axial_force_n": max(float(row["peak_axial_force_n"]) for row in episodes),
        "maximum_lateral_force_n": max(float(row["peak_lateral_force_n"]) for row in episodes),
    }


def main() -> int:
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    marker_path = ROOT / protocol["outputs"]["open_marker"]
    output_path = ROOT / protocol["outputs"]["raw_evaluation"]
    if marker_path.exists() or output_path.exists():
        raise RuntimeError("Shared sealed was already opened; rerun is forbidden")
    preopen = json.loads(PREOPEN.read_text(encoding="utf-8"))
    if not preopen.get("passed") or preopen["protocol_sha256"] != sha256(PROTOCOL):
        raise RuntimeError("Frozen preopen audit is missing, failed, or stale")
    sealed_path = ROOT / protocol["sealed_cohort"]["path"]
    if sha256(sealed_path) != protocol["sealed_cohort"]["file_sha256"]:
        raise RuntimeError("Shared sealed cohort hash changed")
    conditions = json.loads(sealed_path.read_text(encoding="utf-8"))["conditions"]
    calibration_path = ROOT / protocol["execution"]["calibration_path"]
    if sha256(calibration_path) != protocol["execution"]["calibration_sha256"]:
        raise RuntimeError("Calibration hash changed")
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))

    opened_at = utc_now()
    marker = {
        "schema": "step_30_5_30_6_shared_sealed_open_marker_v1",
        "date": "2026-08-23",
        "status": "opened_once_rerun_forbidden",
        "opened_at_utc": opened_at,
        "user_authorization_received": True,
        "protocol_path": PROTOCOL.relative_to(ROOT).as_posix(),
        "protocol_sha256": sha256(PROTOCOL),
        "preopen_audit_path": PREOPEN.relative_to(ROOT).as_posix(),
        "preopen_audit_sha256": sha256(PREOPEN),
        "sealed_file_sha256": sha256(sealed_path),
        "expected_pairs_per_arm": 200,
    }
    with marker_path.open("x", encoding="utf-8") as stream:
        json.dump(marker, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    torch.set_num_threads(int(protocol["execution"]["torch_threads"]))
    rows = []
    for reference_member, method_member in zip(
        protocol["arms"]["reference"]["members"], protocol["arms"]["method"]["members"]
    ):
        if int(reference_member["seed"]) != int(method_member["seed"]):
            raise RuntimeError("Frozen arm seed mismatch")
        seed = int(reference_member["seed"])
        reference_path = ROOT / reference_member["model_path"]
        method_path = ROOT / method_member["model_path"]
        if sha256(reference_path) != reference_member["model_sha256"] or sha256(method_path) != method_member["model_sha256"]:
            raise RuntimeError("Frozen model hash changed after marker creation")
        reference_actor, reference_checkpoint = load_sac_actor(reference_path)
        method_actor, method_checkpoint = load_sac_actor(method_path)
        if int(reference_checkpoint["seed"]) != seed or int(method_checkpoint["seed"]) != seed:
            raise RuntimeError("Checkpoint seed mismatch")
        reference_actor.eval(); method_actor.eval()
        reference_episodes = []
        method_episodes = []
        for condition in conditions:
            reference_episodes.append(
                run_supported_episode(reference_actor, condition, calibration, float(protocol["execution"]["observation_z_threshold"]))
            )
            method_episodes.append(
                run_supported_episode(method_actor, condition, calibration, float(protocol["execution"]["observation_z_threshold"]))
            )
        rows.append(
            {
                "member_index": int(reference_member["member_index"]),
                "seed": seed,
                "reference_model_path": reference_member["model_path"],
                "reference_model_sha256": reference_member["model_sha256"],
                "method_model_path": method_member["model_path"],
                "method_model_sha256": method_member["model_sha256"],
                "reference_episodes": reference_episodes,
                "method_episodes": method_episodes,
                "reference_summary": summarize(reference_episodes),
                "method_summary": summarize(method_episodes),
            }
        )
        print(
            f"seed {seed}: scratch {rows[-1]['reference_summary']['success_count']}/40, "
            f"LfD+rehearsal {rows[-1]['method_summary']['success_count']}/40"
        )
    reference_all = [episode for row in rows for episode in row["reference_episodes"]]
    method_all = [episode for row in rows for episode in row["method_episodes"]]
    result = {
        "schema": "step_30_6_shared_sealed_evaluation_v1",
        "date": "2026-08-23",
        "status": "completed_one_shot_rerun_forbidden",
        "opened_at_utc": opened_at,
        "completed_at_utc": utc_now(),
        "protocol_path": PROTOCOL.relative_to(ROOT).as_posix(),
        "protocol_sha256": sha256(PROTOCOL),
        "open_marker_path": marker_path.relative_to(ROOT).as_posix(),
        "open_marker_sha256": sha256(marker_path),
        "sealed_conditions_path": sealed_path.relative_to(ROOT).as_posix(),
        "sealed_conditions_sha256": sha256(sealed_path),
        "condition_count": 40,
        "members": rows,
        "aggregate": {
            "reference_arm": protocol["arms"]["reference"]["arm_id"],
            "method_arm": protocol["arms"]["method"]["arm_id"],
            "reference": summarize(reference_all),
            "method": summarize(method_all),
            "pairs_per_arm": len(reference_all),
        },
        "sealed_used_for_post_open_tuning": False,
        "rerun_allowed": False,
        "claim_boundary": "Tier_A_shared_sealed_not_full_Isaac_or_real_robot",
    }
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(
        "STEP_30_6_SHARED_SEALED: COMPLETE ONCE "
        f"(scratch {result['aggregate']['reference']['success_count']}/200, "
        f"LfD+rehearsal {result['aggregate']['method']['success_count']}/200)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
