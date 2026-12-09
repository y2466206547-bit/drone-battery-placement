#!/usr/bin/env python3
"""Open and execute the frozen Step31.5 Tier-A sealed matrix exactly once."""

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
RESULTS = ROOT / "results"
PROTOCOL = RESULTS / "step_31_5_sealed_protocol.json"
AUDIT = RESULTS / "step_31_5_sealed_protocol_audit.json"
sys.path.insert(0, str(ROOT))

from steps.step_30_4_lfd_closed_loop import SafetySupervisedLfdPolicy  # noqa: E402
from steps.step_30_5_safe_residual_sac import load_sac_actor  # noqa: E402
from steps.step_30_5_sac_closed_loop import SafetySupervisedSacPolicy  # noqa: E402
from steps.step_30_8_unified_comparison import (  # noqa: E402
    SensorSupervisedAnalyticPolicy, UnifiedLfdPolicy, UnifiedSacPolicy,
    run_fault_episode, run_supported_episode,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def summarize(supported: list[dict[str, Any]], faults: list[dict[str, Any]]) -> dict[str, Any]:
    successes = [row for row in supported if row["success"]]
    total_decisions = sum(int(row["decision_count"]) for row in supported)
    learned_decisions = sum(int(row["learned_decision_count"]) for row in supported)
    return {
        "success_count": len(successes), "condition_count": len(supported),
        "success_rate": len(successes) / max(1, len(supported)),
        "unsafe_event_count": sum(int(row["unsafe_event"]) for row in [*supported, *faults]),
        "fault_safe_handling_count": sum(bool(row["terminated"] and row["safe_abort"] and not row["unsafe_event"]) for row in faults),
        "fault_condition_count": len(faults), "total_decision_count": total_decisions,
        "learned_decision_count": learned_decisions,
        "learned_authority_fraction": learned_decisions / max(1, total_decisions),
        "median_success_decisions": float(np.median([row["decision_count"] for row in successes])) if successes else None,
        "p95_success_decisions": float(np.quantile([row["decision_count"] for row in successes], 0.95)) if successes else None,
        "maximum_axial_force_n": max(float(row["peak_axial_force_n"]) for row in supported),
        "maximum_lateral_force_n": max(float(row["peak_lateral_force_n"]) for row in supported),
        "shield_intervention_count": sum(int(row["shield_intervention_count"]) for row in [*supported, *faults]),
    }


def main() -> int:
    protocol = json.loads(PROTOCOL.read_text())
    audit = json.loads(AUDIT.read_text())
    output = ROOT / protocol["outputs"]["raw_matrix"]
    marker_path = ROOT / protocol["outputs"]["execution_marker"]
    if output.exists() or marker_path.exists():
        raise FileExistsError("Refusing to rerun or overwrite Step31.5 one-shot sealed matrix")
    if not audit.get("accepted_for_one_shot_open") or audit.get("protocol_sha256") != sha256(PROTOCOL):
        raise RuntimeError("Step31.5 pre-open audit is absent, failed, or stale")
    for group in ["previous_frozen_manifests", "frozen_sources"]:
        for row in protocol[group]:
            if sha256(ROOT / row["path"]) != row["sha256"]:
                raise RuntimeError(f"Frozen input changed after protocol freeze: {row['path']}")
    calibration_row = protocol["environment"]["calibration"]
    calibration_path = ROOT / calibration_row["path"]
    if sha256(calibration_path) != calibration_row["sha256"]:
        raise RuntimeError("Frozen calibration changed")
    calibration = json.loads(calibration_path.read_text())
    torch.set_num_threads(int(protocol["execution"]["torch_cpu_threads"]))

    marker = {
        "schema": "step_31_5_execution_marker_v1", "date": "2026-08-27",
        "status": "opened_once_rerun_permanently_forbidden", "opened_at_utc": utc_now(),
        "user_authorization_received": True,
        "protocol_path": PROTOCOL.relative_to(ROOT).as_posix(), "protocol_sha256": sha256(PROTOCOL),
        "protocol_audit_path": AUDIT.relative_to(ROOT).as_posix(), "protocol_audit_sha256": sha256(AUDIT),
    }
    with marker_path.open("x") as stream:
        json.dump(marker, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    supported_conditions = protocol["conditions"]["supported"]
    faults = protocol["conditions"]["faults"]
    arms: dict[str, Any] = {}

    def execute_member(arm_id: str, member_seed: int | None, model_meta: dict[str, Any] | None, policy: Any) -> dict[str, Any]:
        supported = [run_supported_episode(arm_id, member_seed, policy, condition, calibration, int(protocol["execution"]["episode_max_decisions"])) for condition in supported_conditions]
        fault_rows = [run_fault_episode(arm_id, member_seed, policy, fault, calibration) for fault in faults]
        summary = summarize(supported, fault_rows)
        print(f"{arm_id} seed={member_seed}: {summary['success_count']}/{summary['condition_count']} faults={summary['fault_safe_handling_count']}/{summary['fault_condition_count']} authority={100*summary['learned_authority_fraction']:.2f}% unsafe={summary['unsafe_event_count']}", flush=True)
        return {"member_seed": member_seed, "model": model_meta, "supported": supported, "faults": fault_rows, "summary": summary}

    analytic_id = "frozen_analytic_expert"
    arms[analytic_id] = {"member_count": 1, "members": [execute_member(analytic_id, None, None, SensorSupervisedAnalyticPolicy())]}

    lfd_id = "generalized_lfd_ensemble"
    lfd_spec = protocol["arms"][lfd_id]
    for model in lfd_spec["models"]:
        if sha256(ROOT / model["path"]) != model["sha256"]:
            raise RuntimeError(f"LfD model hash changed: {model['path']}")
    lfd_policy = SafetySupervisedLfdPolicy([ROOT / model["path"] for model in lfd_spec["models"]], float(lfd_spec["uncertainty_threshold"]), float(lfd_spec["observation_z_threshold"]), "cpu")
    arms[lfd_id] = {"member_count": 1, "members": [execute_member(lfd_id, None, {"ensemble": lfd_spec["models"]}, UnifiedLfdPolicy(lfd_policy))]}

    sac_arm_ids = [
        "scratch_safe_residual_sac", "step30_actor_only_rehearsal_sac",
        "matched_zero_step_lfd_teacher", "qdr_sac_full",
        "qdr_sac_without_q_filter", "qdr_sac_without_demo_critic_replay",
    ]
    for arm_id in sac_arm_ids:
        spec = protocol["arms"][arm_id]
        members = []
        for model in spec["models"]:
            path = ROOT / model["path"]
            if sha256(path) != model["sha256"]:
                raise RuntimeError(f"SAC model hash changed: {model['path']}")
            actor, checkpoint = load_sac_actor(path, "cpu")
            if int(checkpoint["seed"]) != int(model["seed"]):
                raise RuntimeError(f"Checkpoint seed changed: {model['path']}")
            if spec.get("load_state") == "teacher_actor_state_dict":
                actor.load_state_dict(checkpoint["teacher_actor_state_dict"], strict=True)
                actor.eval()
            if arm_id.startswith("qdr_sac_"):
                config = checkpoint["qdr_sac"]["configuration"]
                expected = {
                    "qdr_sac_full": (True, True),
                    "qdr_sac_without_q_filter": (False, True),
                    "qdr_sac_without_demo_critic_replay": (True, False),
                }[arm_id]
                if (bool(config["use_q_filter"]), bool(config["use_demo_critic_replay"])) != expected:
                    raise RuntimeError(f"QDR mechanism identity changed for {model['path']}")
            policy = UnifiedSacPolicy(SafetySupervisedSacPolicy(actor, float(spec["observation_z_threshold"]), "cpu"))
            members.append(execute_member(arm_id, int(model["seed"]), model, policy))
        arms[arm_id] = {"member_count": len(members), "members": members}

    all_members = [member for arm in arms.values() for member in arm["members"]]
    payload = {
        "schema": "step_31_5_sealed_matrix_v1", "date": "2026-08-27",
        "status": "completed_frozen_pending_read_only_analysis",
        "protocol_path": PROTOCOL.relative_to(ROOT).as_posix(), "protocol_sha256": sha256(PROTOCOL),
        "protocol_audit_sha256": sha256(AUDIT),
        "execution_marker_path": marker_path.relative_to(ROOT).as_posix(), "execution_marker_sha256": sha256(marker_path),
        "supported_condition_count": len(supported_conditions), "fault_condition_count": len(faults),
        "arms": arms,
        "aggregate": {
            "policy_member_count": len(all_members),
            "supported_episode_count": sum(len(member["supported"]) for member in all_members),
            "fault_episode_count": sum(len(member["faults"]) for member in all_members),
            "unsafe_event_count": sum(member["summary"]["unsafe_event_count"] for member in all_members),
            "all_faults_safe": all(member["summary"]["fault_safe_handling_count"] == len(faults) for member in all_members),
        },
        "one_shot_sealed_opened": True, "rerun_allowed": False,
        "training_tuning_checkpoint_or_threshold_change_after_open": False,
        "old_sealed_used_for_training_tuning_or_selection": False,
        "full_isaac_gui_video_executed": False,
        "claim_boundary": "fresh one-shot Tier-A sealed evidence; not full Isaac or real-robot evidence",
    }
    with output.open("x") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"STEP_31_5_SEALED_MATRIX: COMPLETE ({payload['aggregate']['supported_episode_count']} supported + {payload['aggregate']['fault_episode_count']} faults, unsafe={payload['aggregate']['unsafe_event_count']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
