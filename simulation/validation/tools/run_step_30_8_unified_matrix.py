#!/usr/bin/env python3
"""Execute the frozen Step 30.8 four-arm Tier-A comparison once."""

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

from steps.step_30_4_lfd_closed_loop import SafetySupervisedLfdPolicy  # noqa: E402
from steps.step_30_5_safe_residual_sac import load_sac_actor  # noqa: E402
from steps.step_30_5_sac_closed_loop import SafetySupervisedSacPolicy  # noqa: E402
from steps.step_30_8_unified_comparison import (  # noqa: E402
    SensorSupervisedAnalyticPolicy,
    UnifiedLfdPolicy,
    UnifiedSacPolicy,
    run_fault_episode,
    run_supported_episode,
)


PROTOCOL = ROOT / "results/step_30_8_protocol.json"
AUDIT = ROOT / "results/step_30_8_protocol_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def summarize(supported: list[dict[str, Any]], faults: list[dict[str, Any]]) -> dict[str, Any]:
    successes = [row for row in supported if row["success"]]
    total_decisions = sum(row["decision_count"] for row in supported)
    learned_decisions = sum(row["learned_decision_count"] for row in supported)
    return {
        "success_count": len(successes),
        "condition_count": len(supported),
        "success_rate": len(successes) / max(1, len(supported)),
        "unsafe_event_count": sum(row["unsafe_event"] for row in supported + faults),
        "fault_safe_handling_count": sum(
            row["terminated"] and row["safe_abort"] and not row["unsafe_event"]
            for row in faults
        ),
        "fault_condition_count": len(faults),
        "total_decision_count": total_decisions,
        "learned_decision_count": learned_decisions,
        "learned_authority_fraction": learned_decisions / max(1, total_decisions),
        "median_success_decisions": float(np.median([row["decision_count"] for row in successes])) if successes else None,
        "p95_success_decisions": float(np.quantile([row["decision_count"] for row in successes], 0.95)) if successes else None,
        "maximum_axial_force_n": max(row["peak_axial_force_n"] for row in supported),
        "maximum_lateral_force_n": max(row["peak_lateral_force_n"] for row in supported),
        "shield_intervention_count": sum(row["shield_intervention_count"] for row in supported + faults),
    }


def main() -> int:
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    output = ROOT / protocol["outputs"]["raw_matrix"]
    marker_path = ROOT / protocol["outputs"]["execution_marker"]
    if output.exists() or marker_path.exists():
        raise FileExistsError("Refusing to rerun or overwrite Step-30.8 frozen matrix")
    if not audit.get("accepted") or audit.get("protocol_sha256") != sha256(PROTOCOL):
        raise RuntimeError("Step-30.8 protocol audit is missing, failed, or stale")
    if protocol["data_isolation"]["step30_6_shared_sealed_used"]:
        raise RuntimeError("Shared sealed use is forbidden")

    calibration_path = ROOT / protocol["environment"]["calibration"]["path"]
    if sha256(calibration_path) != protocol["environment"]["calibration"]["sha256"]:
        raise RuntimeError("Calibration hash changed")
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    torch.set_num_threads(int(protocol["execution"]["torch_cpu_threads"]))

    marker = {
        "schema": "step_30_8_execution_marker_v1",
        "date": "2026-08-24",
        "status": "opened_once_rerun_forbidden",
        "opened_at_utc": utc_now(),
        "user_authorization_required": True,
        "user_authorization_received": True,
        "protocol_path": PROTOCOL.relative_to(ROOT).as_posix(),
        "protocol_sha256": sha256(PROTOCOL),
        "protocol_audit_sha256": sha256(AUDIT),
    }
    with marker_path.open("x", encoding="utf-8") as stream:
        json.dump(marker, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    supported_conditions = protocol["conditions"]["supported"]
    faults = protocol["conditions"]["faults"]
    arms: dict[str, Any] = {}

    def execute_member(arm_id: str, member_seed: int | None, policy: Any) -> dict[str, Any]:
        supported = [
            run_supported_episode(
                arm_id,
                member_seed,
                policy,
                condition,
                calibration,
                protocol["execution"]["episode_max_decisions"],
            )
            for condition in supported_conditions
        ]
        fault_rows = [
            run_fault_episode(arm_id, member_seed, policy, fault, calibration)
            for fault in faults
        ]
        summary = summarize(supported, fault_rows)
        print(
            f"{arm_id} seed={member_seed}: {summary['success_count']}/{summary['condition_count']} "
            f"faults={summary['fault_safe_handling_count']}/{summary['fault_condition_count']} "
            f"unsafe={summary['unsafe_event_count']}"
        )
        return {
            "member_seed": member_seed,
            "supported": supported,
            "faults": fault_rows,
            "summary": summary,
        }

    analytic_id = "frozen_analytic_expert"
    arms[analytic_id] = {
        "member_count": 1,
        "members": [execute_member(analytic_id, None, SensorSupervisedAnalyticPolicy())],
    }

    lfd_spec = protocol["arms"]["generalized_lfd_ensemble"]
    for model in lfd_spec["models"]:
        if sha256(ROOT / model["path"]) != model["sha256"]:
            raise RuntimeError(f"LfD model hash changed: {model['path']}")
    lfd_policy = SafetySupervisedLfdPolicy(
        [ROOT / model["path"] for model in lfd_spec["models"]],
        lfd_spec["uncertainty_threshold"],
        lfd_spec["observation_z_threshold"],
        "cpu",
    )
    lfd_id = "generalized_lfd_ensemble"
    arms[lfd_id] = {
        "member_count": 1,
        "members": [execute_member(lfd_id, None, UnifiedLfdPolicy(lfd_policy))],
    }

    for arm_id in (
        "scratch_safe_residual_sac",
        "lfd_rehearsal_safe_residual_sac",
        "naive_lfd_initialized_sac_step0",
    ):
        members = []
        for model in protocol["arms"][arm_id]["models"]:
            path = ROOT / model["path"]
            if sha256(path) != model["sha256"]:
                raise RuntimeError(f"SAC model hash changed: {model['path']}")
            actor, payload = load_sac_actor(path, "cpu")
            if int(payload["seed"]) != int(model["seed"]):
                raise RuntimeError(f"SAC checkpoint seed changed: {model['path']}")
            policy = UnifiedSacPolicy(
                SafetySupervisedSacPolicy(
                    actor,
                    protocol["arms"][arm_id]["observation_z_threshold"],
                    "cpu",
                )
            )
            members.append(execute_member(arm_id, int(model["seed"]), policy))
        arms[arm_id] = {"member_count": len(members), "members": members}

    all_members = [member for arm in arms.values() for member in arm["members"]]
    payload = {
        "schema": "step_30_8_unified_matrix_v1",
        "date": "2026-08-24",
        "status": "completed_pending_frozen_analysis",
        "protocol_path": PROTOCOL.relative_to(ROOT).as_posix(),
        "protocol_sha256": sha256(PROTOCOL),
        "protocol_audit_sha256": sha256(AUDIT),
        "execution_marker_path": marker_path.relative_to(ROOT).as_posix(),
        "execution_marker_sha256": sha256(marker_path),
        "supported_condition_count": len(supported_conditions),
        "fault_condition_count": len(faults),
        "arms": arms,
        "aggregate": {
            "supported_episode_count": sum(len(member["supported"]) for member in all_members),
            "fault_episode_count": sum(len(member["faults"]) for member in all_members),
            "unsafe_event_count": sum(member["summary"]["unsafe_event_count"] for member in all_members),
            "all_faults_safe": all(member["summary"]["fault_safe_handling_count"] == len(faults) for member in all_members),
        },
        "step30_6_shared_sealed_accessed": False,
        "model_threshold_or_reward_changed": False,
        "rerun_allowed": False,
        "claim_boundary": "Tier-A frozen expanded comparison; not full Isaac, Step30.9 sealed, or real robot evidence",
    }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(
        "STEP_30_8_UNIFIED_MATRIX: COMPLETE "
        f"({payload['aggregate']['supported_episode_count']} supported + "
        f"{payload['aggregate']['fault_episode_count']} faults, "
        f"unsafe={payload['aggregate']['unsafe_event_count']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
