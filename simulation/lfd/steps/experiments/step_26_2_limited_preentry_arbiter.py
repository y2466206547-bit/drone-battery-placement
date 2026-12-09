#!/usr/bin/env python3
"""Pure fail-closed arbiter for one supervised learned pre-entry correction."""

from __future__ import annotations

from typing import Any

import numpy as np

from steps.experiments.step_26_1_limited_closed_loop_protocol import (
    LEARNED_EXPERT_DISAGREEMENT_MAX_MM,
    LEARNED_FRAME_RESIDUAL_MAX_MM,
    LEARNED_NORM_MAX_MM,
    LEARNED_SINGLE_AXIS_MAX_MM,
    MINIMUM_CONSENSUS_FRAMES,
)


ARBITRATION_SCHEMA = "step_26_2_limited_preentry_arbitration_v1"


def _finite_yz(value: Any) -> np.ndarray | None:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if array.shape != (2,) or not np.all(np.isfinite(array)):
        return None
    return array


def _result(
    *,
    decision: str,
    reason: str,
    fallback: str,
    analytical_yz_mm: np.ndarray,
    candidate_yz_mm: np.ndarray | None = None,
    eligible_frame_count: int = 0,
    maximum_frame_residual_mm: float | None = None,
    disagreement_mm: float | None = None,
    integration_enabled: bool = False,
) -> dict[str, Any]:
    granted = decision == "grant_limited_learned_authority"
    if granted:
        effective = candidate_yz_mm
    elif fallback == "frozen_analytical_correction":
        effective = analytical_yz_mm
    else:
        effective = np.zeros(2, dtype=np.float64)
    learned_applied = (
        candidate_yz_mm
        if granted and integration_enabled
        else np.zeros(2, dtype=np.float64)
    )
    return {
        "schema": ARBITRATION_SCHEMA,
        "decision": decision,
        "reason": reason,
        "fallback": fallback,
        "learned_authority_granted": granted,
        "learned_control_event_count": 1 if granted and integration_enabled else 0,
        "eligible_consensus_frame_count": eligible_frame_count,
        "candidate_learned_correction_yz_mm": (
            None if candidate_yz_mm is None else candidate_yz_mm.round(9).tolist()
        ),
        "analytical_correction_yz_mm": analytical_yz_mm.round(9).tolist(),
        "effective_preentry_correction_yz_mm": effective.round(9).tolist(),
        "maximum_learned_frame_residual_mm": (
            None
            if maximum_frame_residual_mm is None
            else round(maximum_frame_residual_mm, 9)
        ),
        "learned_expert_disagreement_mm": (
            None if disagreement_mm is None else round(disagreement_mm, 9)
        ),
        "integration_enabled": integration_enabled,
        "learned_control_applied_yz_mm": learned_applied.round(9).tolist(),
        "learned_output_controls_robot": bool(granted and integration_enabled),
        "world_x_control_mm": 0.0,
        "rotation_control": False,
        "contact_phase_control": False,
    }


def arbitrate_limited_preentry(
    *,
    analytical_accepted: bool,
    analytical_correction_yz_mm: Any,
    consensus_inlier_sequence_ids: list[int],
    frame_inferences: list[dict[str, Any]],
    integration_enabled: bool = False,
) -> dict[str, Any]:
    """Grant at most one learned Y/Z reference under analytical supervision."""

    analytical = _finite_yz(analytical_correction_yz_mm)
    if analytical is None:
        analytical = np.zeros(2, dtype=np.float64)
        return _result(
            decision="shared_upstream_abort",
            reason="malformed_analytical_correction",
            fallback="existing_controller_fail_closed_abort",
            analytical_yz_mm=analytical,
            integration_enabled=integration_enabled,
        )
    if not analytical_accepted:
        return _result(
            decision="shared_upstream_abort",
            reason="analytical_empty_bay_aggregate_rejected",
            fallback="existing_controller_fail_closed_abort",
            analytical_yz_mm=analytical,
            integration_enabled=integration_enabled,
        )
    consensus = [int(value) for value in consensus_inlier_sequence_ids]
    if len(consensus) < MINIMUM_CONSENSUS_FRAMES or len(set(consensus)) != len(consensus):
        return _result(
            decision="revoke_learned_authority",
            reason="insufficient_or_duplicate_consensus_frames",
            fallback="frozen_analytical_correction",
            analytical_yz_mm=analytical,
            eligible_frame_count=len(consensus),
            integration_enabled=integration_enabled,
        )
    inference_by_sequence: dict[int, dict[str, Any]] = {}
    for row in frame_inferences:
        try:
            sequence_id = int(row["sequence_id"])
        except (KeyError, TypeError, ValueError):
            continue
        if sequence_id in inference_by_sequence:
            return _result(
                decision="revoke_learned_authority",
                reason="duplicate_model_inference_sequence",
                fallback="frozen_analytical_correction",
                analytical_yz_mm=analytical,
                eligible_frame_count=len(consensus),
                integration_enabled=integration_enabled,
            )
        inference_by_sequence[sequence_id] = row["inference"]
    if any(sequence_id not in inference_by_sequence for sequence_id in consensus):
        return _result(
            decision="revoke_learned_authority",
            reason="missing_model_inference_for_consensus_frame",
            fallback="frozen_analytical_correction",
            analytical_yz_mm=analytical,
            eligible_frame_count=len(consensus),
            integration_enabled=integration_enabled,
        )
    predictions = []
    for sequence_id in consensus:
        inference = inference_by_sequence[sequence_id]
        if inference.get("decision") != "accept":
            return _result(
                decision="revoke_learned_authority",
                reason=f"model_gate_reject:{inference.get('reason', 'unknown')}",
                fallback="frozen_analytical_correction",
                analytical_yz_mm=analytical,
                eligible_frame_count=len(consensus),
                integration_enabled=integration_enabled,
            )
        prediction = _finite_yz(inference.get("candidate_prediction_yz_mm"))
        if prediction is None:
            return _result(
                decision="revoke_learned_authority",
                reason="malformed_or_nonfinite_model_candidate",
                fallback="frozen_analytical_correction",
                analytical_yz_mm=analytical,
                eligible_frame_count=len(consensus),
                integration_enabled=integration_enabled,
            )
        predictions.append(prediction)
    prediction_array = np.asarray(predictions, dtype=np.float64)
    candidate = np.median(prediction_array, axis=0)
    residual = np.linalg.norm(prediction_array - candidate[None, :], axis=1)
    maximum_residual = float(np.max(residual))
    disagreement = float(np.linalg.norm(candidate - analytical))
    common = {
        "analytical_yz_mm": analytical,
        "candidate_yz_mm": candidate,
        "eligible_frame_count": len(consensus),
        "maximum_frame_residual_mm": maximum_residual,
        "disagreement_mm": disagreement,
        "integration_enabled": integration_enabled,
    }
    if maximum_residual > LEARNED_FRAME_RESIDUAL_MAX_MM:
        return _result(
            decision="revoke_learned_authority",
            reason="learned_frame_consensus_residual_exceeded",
            fallback="frozen_analytical_correction",
            **common,
        )
    if float(np.max(np.abs(candidate))) > LEARNED_SINGLE_AXIS_MAX_MM:
        return _result(
            decision="revoke_learned_authority",
            reason="strict_learned_single_axis_limit_exceeded",
            fallback="frozen_analytical_correction",
            **common,
        )
    if float(np.linalg.norm(candidate)) > LEARNED_NORM_MAX_MM:
        return _result(
            decision="revoke_learned_authority",
            reason="strict_learned_norm_limit_exceeded",
            fallback="frozen_analytical_correction",
            **common,
        )
    if disagreement > LEARNED_EXPERT_DISAGREEMENT_MAX_MM:
        return _result(
            decision="revoke_learned_authority",
            reason="learned_expert_disagreement_exceeded",
            fallback="frozen_analytical_correction",
            **common,
        )
    return _result(
        decision="grant_limited_learned_authority",
        reason="all_supervisory_gates_pass",
        fallback="not_used",
        **common,
    )


__all__ = ["ARBITRATION_SCHEMA", "arbitrate_limited_preentry"]
