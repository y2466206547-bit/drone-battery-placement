#!/usr/bin/env python3
"""Apply the pre-frozen paired statistics to the one-shot shared-sealed result."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_30_6_shared_sealed_protocol.json"
RAW = ROOT / "results/step_30_6_shared_sealed_evaluation.json"
OUTPUT = ROOT / "results/step_30_6_shared_sealed_analysis.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_two_sided(positive: int, negative: int) -> float:
    n = positive + negative
    if n == 0:
        return 1.0
    tail = min(positive, negative)
    return min(1.0, 2.0 * sum(math.comb(n, k) for k in range(tail + 1)) / (2 ** n))


def matrix(raw: dict, arm: str, field: str) -> np.ndarray:
    return np.asarray([[episode[field] for episode in row[f"{arm}_episodes"]] for row in raw["members"]])


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite shared-sealed analysis")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    raw = json.loads(RAW.read_text(encoding="utf-8"))
    if raw["protocol_sha256"] != sha256(PROTOCOL):
        raise RuntimeError("Raw result does not match frozen analysis protocol")
    ref_success = matrix(raw, "reference", "success").astype(bool)
    method_success = matrix(raw, "method", "success").astype(bool)
    ref_decisions = matrix(raw, "reference", "decision_count").astype(float)
    method_decisions = matrix(raw, "method", "decision_count").astype(float)
    ref_force = matrix(raw, "reference", "peak_axial_force_n").astype(float)
    method_force = matrix(raw, "method", "peak_axial_force_n").astype(float)
    both = ref_success & method_success
    ref_only = ref_success & ~method_success
    method_only = ~ref_success & method_success
    per_seed_success_difference = method_success.sum(axis=1) - ref_success.sum(axis=1)
    per_seed_decision_savings = np.asarray([
        np.median(ref_decisions[i, both[i]] - method_decisions[i, both[i]]) for i in range(5)
    ])
    per_seed_force_savings = np.asarray([
        np.median(ref_force[i, both[i]] - method_force[i, both[i]]) for i in range(5)
    ])

    draws = int(protocol["analysis_contract"]["bootstrap_draws"])
    rng = np.random.default_rng(int(protocol["analysis_contract"]["bootstrap_seed"]))
    success_boot = np.empty(draws, dtype=float)
    decision_boot = np.empty(draws, dtype=float)
    force_boot = np.empty(draws, dtype=float)
    for draw in range(draws):
        sampled_ref_success = []
        sampled_method_success = []
        sampled_decisions = []
        sampled_force = []
        for seed in rng.integers(0, 5, size=5):
            conditions = rng.integers(0, 40, size=40)
            sampled_ref_success.extend(ref_success[seed, conditions].tolist())
            sampled_method_success.extend(method_success[seed, conditions].tolist())
            valid = both[seed, conditions]
            sampled_decisions.extend((ref_decisions[seed, conditions][valid] - method_decisions[seed, conditions][valid]).tolist())
            sampled_force.extend((ref_force[seed, conditions][valid] - method_force[seed, conditions][valid]).tolist())
        success_boot[draw] = np.mean(sampled_method_success) - np.mean(sampled_ref_success)
        decision_boot[draw] = np.median(sampled_decisions)
        force_boot[draw] = np.median(sampled_force)

    reference_total = int(ref_success.sum())
    method_total = int(method_success.sum())
    unsafe_reference = int(raw["aggregate"]["reference"]["unsafe_event_count"])
    unsafe_method = int(raw["aggregate"]["method"]["unsafe_event_count"])
    success_ci = [float(np.quantile(success_boot, 0.025)), float(np.quantile(success_boot, 0.975))]
    decision_ci = [float(np.quantile(decision_boot, 0.025)), float(np.quantile(decision_boot, 0.975))]
    force_ci = [float(np.quantile(force_boot, 0.025)), float(np.quantile(force_boot, 0.975))]
    reliability_preserved = method_total >= reference_total and unsafe_reference == 0 and unsafe_method == 0
    decision_supported = decision_ci[0] > 0.0
    payload = {
        "schema": "step_30_6_shared_sealed_analysis_v1",
        "date": "2026-08-23",
        "status": "completed_from_single_frozen_run",
        "protocol_sha256": sha256(PROTOCOL),
        "raw_evaluation_sha256": sha256(RAW),
        "pairs_per_arm": 200,
        "success": {
            "reference_successes": reference_total,
            "method_successes": method_total,
            "reference_success_rate": reference_total / 200.0,
            "method_success_rate": method_total / 200.0,
            "method_minus_reference_rate": (method_total - reference_total) / 200.0,
            "hierarchical_bootstrap_method_minus_reference_rate_ci95": success_ci,
            "reference_only_success_count": int(ref_only.sum()),
            "method_only_success_count": int(method_only.sum()),
            "discordant_exact_two_sided_p": exact_two_sided(int(method_only.sum()), int(ref_only.sum())),
            "per_seed_method_minus_reference_success_count": per_seed_success_difference.tolist(),
            "reliability_preserved_by_frozen_rule": reliability_preserved,
        },
        "decision_efficiency": {
            "paired_both_success_count": int(both.sum()),
            "per_seed_median_reference_minus_method_decisions": per_seed_decision_savings.tolist(),
            "median_seed_reference_minus_method_decisions": float(np.median(per_seed_decision_savings)),
            "hierarchical_bootstrap_reference_minus_method_median_ci95": decision_ci,
            "per_seed_direction_exact_two_sided_p": exact_two_sided(int((per_seed_decision_savings > 0).sum()), int((per_seed_decision_savings < 0).sum())),
            "independent_efficiency_supported_by_frozen_rule": decision_supported,
        },
        "force": {
            "per_seed_median_reference_minus_method_axial_force_n": per_seed_force_savings.tolist(),
            "median_seed_reference_minus_method_axial_force_n": float(np.median(per_seed_force_savings)),
            "hierarchical_bootstrap_reference_minus_method_median_ci95_n": force_ci,
            "reference_maximum_axial_force_n": float(raw["aggregate"]["reference"]["maximum_axial_force_n"]),
            "method_maximum_axial_force_n": float(raw["aggregate"]["method"]["maximum_axial_force_n"]),
            "reference_unsafe_events": unsafe_reference,
            "method_unsafe_events": unsafe_method,
        },
        "authority": {
            "reference_learned_authority_fraction": float(raw["aggregate"]["reference"]["learned_authority_fraction"]),
            "method_learned_authority_fraction": float(raw["aggregate"]["method"]["learned_authority_fraction"]),
        },
        "sample_efficiency_from_frozen_development_evidence": {
            "scratch_median_steps_to_joint_qualification": 20000.0,
            "lfd_initialization_median_steps_to_joint_qualification": 0.0,
            "offline_demonstration_train_decisions_reported_separately": 40634,
        },
        "frozen_claims": {
            "reliability": "preserved_or_improved" if reliability_preserved else "not_preserved_by_frozen_rule",
            "decision_efficiency": "independently_supported" if decision_supported else "not_independently_supported",
            "safety": "zero_unsafe_both_arms" if unsafe_reference == unsafe_method == 0 else "unsafe_event_observed",
            "boundary": "Tier_A shared sealed only; no post-open tuning, no rerun, not full Isaac or real-robot evidence",
        },
        "bootstrap_draws": draws,
        "bootstrap_seed": int(protocol["analysis_contract"]["bootstrap_seed"]),
        "sealed_used_for_tuning": False,
        "rerun_performed": False,
    }
    with OUTPUT.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(
        "STEP_30_6_SHARED_SEALED_ANALYSIS: COMPLETE "
        f"(success {reference_total}/200 vs {method_total}/200, decision CI {decision_ci})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
