#!/usr/bin/env python3
"""Verify LfD transfer changes only the SAC deterministic actor pathway."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from steps.step_30_2_local_insertion_env import ACTION_HIGH, ACTION_LOW  # noqa: E402
from steps.step_30_5_safe_residual_sac import SacAgent, SacHyperparameters  # noqa: E402
from steps.step_30_6_lfd_sac_initialization import load_lfd_mean_initializer  # noqa: E402


OUTPUT = ROOT / "results/step_30_6_lfd_sac_initialization_tests.json"


def main() -> int:
    training = json.loads((ROOT / "results/step_30_6_lfd_initialization_training.json").read_text(encoding="utf-8"))
    normalization = json.loads((ROOT / "results/step_30_5_training_domain_normalization.json").read_text(encoding="utf-8"))
    checks = []
    for member in training["members"]:
        seed = int(member["paired_rl_seed"])
        torch.manual_seed(seed)
        agent = SacAgent(
            np.asarray(normalization["observation_mean"], dtype=np.float32),
            np.asarray(normalization["observation_std"], dtype=np.float32),
            ACTION_LOW, ACTION_HIGH, SacHyperparameters(), torch.device("cpu"),
        )
        log_std_before = {key: value.clone() for key, value in agent.actor.log_std_head.state_dict().items()}
        critic_before = {key: value.clone() for key, value in agent.critic_1.state_dict().items()}
        mean_before = agent.actor.mean_head.weight.clone()
        payload = load_lfd_mean_initializer(agent.actor, ROOT / member["path"])
        checks.extend([
            {"name": f"seed_{seed}_mean_changed", "passed": not torch.equal(mean_before, agent.actor.mean_head.weight)},
            {"name": f"seed_{seed}_log_std_exact", "passed": all(torch.equal(value, agent.actor.log_std_head.state_dict()[key]) for key, value in log_std_before.items())},
            {"name": f"seed_{seed}_critic_exact", "passed": all(torch.equal(value, agent.critic_1.state_dict()[key]) for key, value in critic_before.items())},
            {"name": f"seed_{seed}_mapping", "passed": int(payload["paired_rl_seed"]) == seed},
        ])
    checks.extend([
        {"name": "training_accepted", "passed": training["accepted"] is True},
        {"name": "sealed_closed", "passed": training["sealed_conditions_executed"] is False},
    ])
    passed = all(row["passed"] for row in checks)
    payload = {"schema": "step_30_6_lfd_sac_initialization_tests_v1", "passed": passed, "passed_count": sum(row["passed"] for row in checks), "check_count": len(checks), "checks": checks}
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_6_LFD_SAC_INITIALIZATION_TESTS: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
