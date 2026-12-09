#!/usr/bin/env python3
"""Freeze a two-candidate demonstration-rehearsal study."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/step_30_6_training_protocol.json"
OUTPUT = ROOT / "results/step_30_6_rehearsal_tuning_protocol.json"
CANDIDATE_DIR = ROOT / "results/step_30_6_rehearsal_candidate_protocols"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    if OUTPUT.exists() or CANDIDATE_DIR.exists():
        raise FileExistsError("Refusing to overwrite rehearsal tuning protocol")
    base = json.loads(BASE.read_text(encoding="utf-8"))
    seeds = [306100, 306101]
    stream_starts = {"306100": 3121000, "306101": 3131000}
    original_initializers = list(base["lfd_initializers"]["seed_mapping"].values())
    candidates = []
    for interval in (1, 4):
        candidate_id = f"rehearsal_every_{interval}"
        protocol = json.loads(json.dumps(base))
        protocol["schema"] = "step_30_6_rehearsal_tuning_candidate_v1"
        protocol["status"] = "frozen_development_only"
        protocol["training_seeds"] = seeds
        protocol["training_condition_streams"] = {
            str(seed): {
                "seed_start": stream_starts[str(seed)],
                "condition_count": 4096,
                "generator": "steps.step_30_5_conditions.training_condition",
                "same_ordered_stream_across_candidates": True,
            }
            for seed in seeds
        }
        protocol["training"]["environment_steps_per_seed"] = 40000
        protocol["training"]["environment_steps_total"] = 80000
        protocol["training"]["evaluation_steps"] = [10000, 20000, 30000, 40000]
        protocol["lfd_initializers"]["seed_mapping"] = {
            str(seed): original_initializers[index]
            for index, seed in enumerate(seeds)
        }
        protocol["demo_rehearsal"] = {
            "enabled": True,
            "every_sac_updates": interval,
            "train_demonstrations_path": "results/step_30_2_expert_demonstrations/train.npz",
            "train_demonstrations_sha256": sha256(ROOT / "results/step_30_2_expert_demonstrations/train.npz"),
            "rare_weight": 8.0,
            "critic_rehearsal": False,
        }
        path = CANDIDATE_DIR / f"{candidate_id}.json"
        write(path, protocol)
        candidates.append({"candidate_id": candidate_id, "interval": interval, "path": path.relative_to(ROOT).as_posix(), "sha256": sha256(path)})
    payload = {
        "schema": "step_30_6_rehearsal_tuning_protocol_v1",
        "date": "2026-08-22",
        "status": "frozen_before_execution",
        "naive_lfd_init_preserved": {"path": "results/step_30_6_training.json", "sha256": sha256(ROOT / "results/step_30_6_training.json")},
        "tuning_seeds": seeds,
        "same_streams": True,
        "candidates": candidates,
        "selection_rule": [
            "maximize_minimum_post_update_success_count",
            "maximize_total_post_update_success_count",
            "minimize_median_success_decisions_at_selected_post_update_checkpoints",
            "minimize_rehearsal_frequency_and_candidate_id",
        ],
        "post_update_checkpoint_required": True,
        "fixed": ["SAC", "normalization", "reward", "shield", "learning_starts", "optimizer_budget", "conditions"],
        "shared_sealed_executed": False,
    }
    write(OUTPUT, payload)
    print("STEP_30_6_REHEARSAL_TUNING_PROTOCOL: PASS (2 candidates, 2 new seeds, sealed closed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
