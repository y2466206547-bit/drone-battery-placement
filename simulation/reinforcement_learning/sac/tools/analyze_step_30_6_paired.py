#!/usr/bin/env python3
"""Paired scratch/naive-LfD/LfD-rehearsal Step-30.6 statistics."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_30_6_paired_analysis.json"


def load(name: str) -> dict:
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def episode_matrix(payload: dict, field: str) -> np.ndarray:
    return np.asarray(
        [[episode[field] for episode in member["selected_development"]["episodes"]] for member in payload["members"]]
    )


def sign_p(values: np.ndarray) -> float:
    values = values[values != 0]
    n = len(values); positive = int((values > 0).sum())
    tail = min(positive, n - positive)
    return min(1.0, 2.0 * sum(math.comb(n, k) for k in range(tail + 1)) / (2 ** n)) if n else 1.0


def compare(reference: dict, method: dict, name: str) -> dict:
    ref_success = episode_matrix(reference, "success").astype(bool)
    method_success = episode_matrix(method, "success").astype(bool)
    ref_decisions = episode_matrix(reference, "decision_count").astype(float)
    method_decisions = episode_matrix(method, "decision_count").astype(float)
    ref_force = episode_matrix(reference, "peak_axial_force_n").astype(float)
    method_force = episode_matrix(method, "peak_axial_force_n").astype(float)
    both = ref_success & method_success
    per_seed_decision = np.asarray([np.median(ref_decisions[i, both[i]] - method_decisions[i, both[i]]) for i in range(5)])
    per_seed_force = np.asarray([np.median(ref_force[i, both[i]] - method_force[i, both[i]]) for i in range(5)])
    rng = np.random.default_rng(306600)
    boot = np.empty(100000, dtype=float)
    for draw in range(len(boot)):
        values = []
        for seed in rng.integers(0, 5, size=5):
            conditions = rng.integers(0, 32, size=32)
            valid = both[seed, conditions]
            values.extend((ref_decisions[seed, conditions][valid] - method_decisions[seed, conditions][valid]).tolist())
        boot[draw] = np.median(values)
    return {
        "comparison": name,
        "reference_successes": int(ref_success.sum()),
        "method_successes": int(method_success.sum()),
        "paired_both_success_count": int(both.sum()),
        "reference_only_success": int((ref_success & ~method_success).sum()),
        "method_only_success": int((~ref_success & method_success).sum()),
        "per_seed_median_decision_savings": per_seed_decision.tolist(),
        "median_seed_decision_savings": float(np.median(per_seed_decision)),
        "hierarchical_bootstrap_median_decision_savings_ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
        "exact_sign_test_p_two_sided": sign_p(per_seed_decision),
        "per_seed_median_axial_force_savings_n": per_seed_force.tolist(),
        "median_seed_axial_force_savings_n": float(np.median(per_seed_force)),
    }


def main() -> int:
    scratch = load("results/step_30_5_training_v4.json")
    naive = load("results/step_30_6_training.json")
    rehearsal = load("results/step_30_6_rehearsal_training.json")
    for seed_index in range(5):
        ids = [
            [row["condition_id"] for row in payload["members"][seed_index]["selected_development"]["episodes"]]
            for payload in (scratch, naive, rehearsal)
        ]
        if not (ids[0] == ids[1] == ids[2]):
            raise RuntimeError("Paired condition order mismatch")
    payload = {
        "schema": "step_30_6_three_arm_paired_analysis_v1",
        "date": "2026-08-22",
        "condition_model_pairs_per_arm": 160,
        "bootstrap_draws": 100000,
        "bootstrap_seed": 306600,
        "comparisons": [
            compare(naive, rehearsal, "naive_lfd_initialization_vs_lfd_rehearsal_sac"),
            compare(scratch, rehearsal, "scratch_sac_v4_vs_lfd_rehearsal_sac"),
        ],
        "sample_efficiency": {
            "scratch_median_steps_to_joint_qualification": 20000.0,
            "lfd_initialization_median_steps_to_joint_qualification": 0.0,
            "ratio": 0.0,
            "demonstration_train_decisions": 40634,
            "claim_boundary": "RL_environment_steps_exclude_offline_demonstration_collection_and_pretraining_cost",
        },
        "shared_sealed_conditions_executed": False,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("STEP_30_6_PAIRED_ANALYSIS: PASS (160 pairs/arm, 100000 hierarchical bootstrap draws, sealed closed)")
    return 0


if __name__ == "__main__": raise SystemExit(main())
