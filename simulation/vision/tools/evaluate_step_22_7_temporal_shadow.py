#!/usr/bin/env python3
"""Regression-test delayed, stale, dropped, and recovering shadow frames."""

from __future__ import annotations

import copy
import json
from pathlib import Path

try:
    from tools.step_22_7_temporal_shadow import TemporalShadowGate
except ModuleNotFoundError:
    from step_22_7_temporal_shadow import TemporalShadowGate

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/step_22_6_visual_shadow_yaw_plus2.json"
OUTPUT = ROOT / "results/step_22_7_temporal_shadow_evaluation.json"

source = json.loads(SOURCE.read_text())
base = source["recommendation"]
jump = copy.deepcopy(base)
jump["suggested_correction_world_m"][1] += 0.003
jump["suggested_correction_yz_mm"][0] += 3.0
spatially_rejected = copy.deepcopy(base)
spatially_rejected["accepted_for_future_contact_free_use"] = False
malformed = copy.deepcopy(base)
malformed["suggested_correction_world_m"] = [0.0, None, 0.0]

# Entries are: label, processing time, sequence, observation time, recommendation.
sequence = [
    ("warmup_1", 0.000, 0, 0.000, base),
    ("warmup_2", 0.033, 1, 0.033, base),
    ("tracking_initial", 0.066, 2, 0.066, base),
    ("single_drop", 0.099, 3, None, None),
    ("recover_drop_1", 0.132, 4, 0.132, base),
    ("recover_drop_2", 0.165, 5, 0.165, base),
    ("recover_drop_3", 0.198, 6, 0.198, base),
    ("bounded_delay_100ms", 0.331, 7, 0.231, base),
    ("stale_214ms", 0.364, 8, 0.150, base),
    ("recover_stale_1", 0.397, 9, 0.397, base),
    ("recover_stale_2", 0.430, 10, 0.430, base),
    ("recover_stale_3", 0.463, 11, 0.463, base),
    ("out_of_order_sequence", 0.496, 10, 0.496, base),
    ("recover_order_1", 0.529, 12, 0.529, base),
    ("recover_order_2", 0.562, 13, 0.562, base),
    ("recover_order_3", 0.595, 14, 0.595, base),
    ("drop_1", 0.628, 15, None, None),
    ("drop_2", 0.661, 16, None, None),
    ("drop_3_limit", 0.694, 17, None, None),
    ("recover_limit_1", 0.727, 18, 0.727, base),
    ("recover_limit_2", 0.760, 19, 0.760, base),
    ("recover_limit_3", 0.793, 20, 0.793, base),
    ("jump_3mm", 0.826, 21, 0.826, jump),
    ("recover_jump_1", 0.859, 22, 0.859, base),
    ("recover_jump_2", 0.892, 23, 0.892, base),
    ("recover_jump_3", 0.925, 24, 0.925, base),
    ("future_timestamp", 0.958, 25, 0.978, base),
    ("recover_future_1", 0.991, 26, 0.991, base),
    ("recover_future_2", 1.024, 27, 1.024, base),
    ("recover_future_3", 1.057, 28, 1.057, base),
    ("spatial_gate_rejected", 1.090, 29, 1.090, spatially_rejected),
    ("recover_spatial_1", 1.123, 30, 1.123, base),
    ("recover_spatial_2", 1.156, 31, 1.156, base),
    ("recover_spatial_3", 1.189, 32, 1.189, base),
    ("malformed_suggestion", 1.222, 33, 1.222, malformed),
    ("recover_malformed_1", 1.255, 34, 1.255, base),
    ("recover_malformed_2", 1.288, 35, 1.288, base),
    ("recover_malformed_3", 1.321, 36, 1.321, base),
]

gate = TemporalShadowGate()
rows = []
for label, now_s, sequence_id, observation_s, recommendation in sequence:
    result = gate.process(
        now_s=now_s,
        sequence_id=sequence_id,
        observation_timestamp_s=observation_s,
        recommendation=recommendation,
    )
    rows.append({"label": label, **result})

by_label = {row["label"]: row for row in rows}

# A GUI renderer can produce one spatially valid but displaced first sample.
# It must not permanently anchor recovery to that outlier: both the
# discontinuity and the first replacement candidate remain blocked, followed
# by the usual three-frame recovery requirement.
startup_gate = TemporalShadowGate()
startup_sequence = [
    ("startup_outlier", 0.000, 0, 0.000, jump),
    ("startup_rebase", 0.033, 1, 0.033, base),
    ("startup_recovery_1", 0.066, 2, 0.066, base),
    ("startup_recovery_2", 0.099, 3, 0.099, base),
    ("startup_recovery_3", 0.132, 4, 0.132, base),
]
startup_rows = []
for label, now_s, sequence_id, observation_s, recommendation in startup_sequence:
    result = startup_gate.process(
        now_s=now_s,
        sequence_id=sequence_id,
        observation_timestamp_s=observation_s,
        recommendation=recommendation,
    )
    startup_rows.append({"label": label, **result})
startup_by_label = {row["label"]: row for row in startup_rows}
startup_rebase_passed = bool(
    startup_by_label["startup_outlier"]["state"] == "recovering_shadow"
    and startup_by_label["startup_rebase"]["state"]
    == "rejected_suggestion_jump"
    and startup_by_label["startup_recovery_3"]["state"]
    == "tracking_shadow"
    and all(
        not row["applied_to_control"]
        and row["applied_control_correction_world_m"] == [0.0, 0.0, 0.0]
        for row in startup_rows
    )
)
expected_states = {
    "warmup_1": "recovering_shadow",
    "warmup_2": "recovering_shadow",
    "tracking_initial": "tracking_shadow",
    "single_drop": "rejected_dropout_grace",
    "recover_drop_3": "tracking_shadow",
    "bounded_delay_100ms": "tracking_shadow",
    "stale_214ms": "rejected_stale",
    "recover_stale_3": "tracking_shadow",
    "out_of_order_sequence": "rejected_out_of_order_sequence",
    "recover_order_3": "tracking_shadow",
    "drop_1": "rejected_dropout_grace",
    "drop_2": "rejected_dropout_grace",
    "drop_3_limit": "rejected_dropout_limit",
    "recover_limit_3": "tracking_shadow",
    "jump_3mm": "rejected_suggestion_jump",
    "recover_jump_3": "tracking_shadow",
    "future_timestamp": "rejected_future_timestamp",
    "recover_future_3": "tracking_shadow",
    "spatial_gate_rejected": "rejected_spatial_gate",
    "recover_spatial_3": "tracking_shadow",
    "malformed_suggestion": "rejected_nonfinite_suggestion",
    "recover_malformed_3": "tracking_shadow",
}
state_checks = {
    label: by_label[label]["state"] == expected
    for label, expected in expected_states.items()
}
tracking_labels = [
    label
    for label, expected in expected_states.items()
    if expected == "tracking_shadow"
]
fault_labels = [
    label
    for label, expected in expected_states.items()
    if expected.startswith("rejected_")
]
all_control_zero = all(
    not row["applied_to_control"]
    and row["applied_control_correction_world_m"] == [0.0, 0.0, 0.0]
    for row in rows
)
output = {
    "stage": 7,
    "step": "22.7",
    "method": "stateful temporal safety regression for shadow observations",
    "source_shadow_result": str(SOURCE.resolve()),
    "configuration": {
        "max_age_ms": gate.max_age_s * 1000.0,
        "max_future_lead_ms": gate.max_future_lead_s * 1000.0,
        "max_consecutive_drops": gate.max_consecutive_drops,
        "recovery_valid_frames": gate.recovery_valid_frames,
        "max_suggestion_jump_mm": gate.max_suggestion_jump_m * 1000.0,
    },
    "frame_count": len(rows),
    "timeline": rows,
    "expected_state_checks": state_checks,
    "summary": {
        "all_expected_states_passed": all(state_checks.values()),
        "bounded_100ms_delay_accepted": by_label["bounded_delay_100ms"][
            "temporally_accepted"
        ],
        "stale_214ms_rejected": not by_label["stale_214ms"][
            "temporally_accepted"
        ],
        "third_consecutive_drop_hit_limit": (
            by_label["drop_3_limit"]["state"] == "rejected_dropout_limit"
        ),
        "out_of_order_rejected": not by_label["out_of_order_sequence"][
            "temporally_accepted"
        ],
        "jump_3mm_rejected": not by_label["jump_3mm"][
            "temporally_accepted"
        ],
        "future_timestamp_rejected": not by_label["future_timestamp"][
            "temporally_accepted"
        ],
        "spatial_gate_rejection_propagated": not by_label[
            "spatial_gate_rejected"
        ]["temporally_accepted"],
        "malformed_suggestion_rejected": not by_label[
            "malformed_suggestion"
        ]["temporally_accepted"],
        "three_valid_frames_recovered_each_fault": all(
            by_label[label]["temporally_accepted"] for label in tracking_labels
        ),
        "all_fault_frames_blocked": all(
            not by_label[label]["would_forward_shadow_recommendation"]
            for label in fault_labels
        ),
        "all_control_outputs_zero": all_control_zero,
        "startup_outlier_rebased_then_recovered": startup_rebase_passed,
    },
    "startup_outlier_recovery_regression": {
        "timeline": startup_rows,
        "passed": startup_rebase_passed,
        "contract": (
            "The discontinuous startup sample and first new candidate are "
            "both blocked; three following consistent frames are required "
            "before tracking resumes."
        ),
    },
    "passed": bool(
        all(state_checks.values())
        and by_label["bounded_delay_100ms"]["temporally_accepted"]
        and all(
            not by_label[label]["would_forward_shadow_recommendation"]
            for label in fault_labels
        )
        and all_control_zero
        and startup_rebase_passed
    ),
    "boundary": (
        "This is a deterministic synthetic arrival timeline over one frozen "
        "shadow recommendation. It does not model image motion, network "
        "jitter distributions, or apply any visual correction to control."
    ),
}
OUTPUT.write_text(
    json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
)
print(
    "STEP_22_7_TEMPORAL_SHADOW: "
    f"{'SUCCESS' if output['passed'] else 'FAILED'} "
    f"frames={len(rows)} checks={len(state_checks)} "
    "applied_to_control=False"
)
print(OUTPUT)
