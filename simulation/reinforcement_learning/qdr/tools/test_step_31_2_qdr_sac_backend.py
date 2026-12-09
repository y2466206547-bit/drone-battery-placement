#!/usr/bin/env python3
"""Synthetic/unit tests for Step31.2 QDR-SAC; no environment training."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "step_31_2_backend_unit_tests.json"

import sys

sys.path.insert(0, str(ROOT))

from steps.step_30_5_safe_residual_sac import ReplayBuffer, SacHyperparameters  # noqa: E402
from steps.step_31_2_qdr_sac import (  # noqa: E402
    TRAIN_DEMONSTRATIONS,
    TRAIN_SHA256,
    DemonstrationTransitions,
    QdrSacAgent,
    QdrSacConfiguration,
    demonstration_batch_size,
    load_training_demonstrations,
    q_filter_mask,
    q_filtered_behavior_loss,
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tensors_equal(
    left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]
) -> bool:
    return left.keys() == right.keys() and all(
        torch.equal(left[key], right[key]) for key in left
    )


def state_clone(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in module.state_dict().items()
    }


def expect_raises(exception: type[BaseException], function, *args, **kwargs) -> bool:
    try:
        function(*args, **kwargs)
    except exception:
        return True
    return False


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.2 unit-test result already exists")
    torch.set_num_threads(1)
    torch.manual_seed(31_000_001)
    rng = np.random.default_rng(31_000_001)
    normalization = json.loads(
        (RESULTS / "step_30_5_training_domain_normalization.json").read_text()
    )
    action_low = np.asarray(normalization["action_low"], dtype=np.float32)
    action_high = np.asarray(normalization["action_high"], dtype=np.float32)
    observation_mean = np.zeros(22, dtype=np.float32)
    observation_std = np.ones(22, dtype=np.float32)
    row_count = 32
    observations = rng.normal(0.0, 0.1, size=(row_count, 22)).astype(np.float32)
    next_observations = (
        observations + rng.normal(0.0, 0.01, size=observations.shape)
    ).astype(np.float32)
    actions = rng.uniform(action_low, action_high, size=(row_count, 6)).astype(
        np.float32
    )
    rewards = rng.normal(0.0, 0.2, size=row_count).astype(np.float32)
    dones = np.zeros(row_count, dtype=np.float32)
    dones[7::8] = 1.0
    synthetic = DemonstrationTransitions.synthetic_for_unit_test(
        observations,
        actions,
        rewards,
        next_observations,
        dones,
        seed=31_000_002,
    )
    config = QdrSacConfiguration(
        demonstration_fraction=0.25,
        anchor_scale=2.5,
        maximum_anchor_coefficient=100.0,
        q_filter_margin=0.0,
        q_scale_epsilon=1e-6,
        use_q_filter=True,
        use_demo_critic_replay=True,
    )
    hp = SacHyperparameters(batch_size=8, learning_rate=3e-4)
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool, detail: object | None = None) -> None:
        row: dict[str, object] = {"name": name, "passed": bool(passed)}
        if detail is not None:
            row["detail"] = detail
        checks.append(row)

    check("synthetic_rows", synthetic.size == row_count)
    check("synthetic_provenance", synthetic.provenance == "synthetic_unit_test_only")
    check("synthetic_immutable", not synthetic.observations.flags.writeable)
    check("synthetic_shapes", synthetic.observations.shape == (32, 22) and synthetic.actions.shape == (32, 6))
    check("synthetic_done_shape", synthetic.dones.shape == (32, 1))
    check("synthetic_action_bounds", not expect_raises(ValueError, synthetic.validate_action_bounds, action_low, action_high))
    check(
        "synthetic_seed_namespace_rejects_old_seed",
        expect_raises(
            PermissionError,
            DemonstrationTransitions.synthetic_for_unit_test,
            observations,
            actions,
            rewards,
            next_observations,
            dones,
            seed=300001,
        ),
    )
    bad_observations = observations.copy()
    bad_observations[0, 0] = np.nan
    check(
        "nonfinite_demonstration_rejected",
        expect_raises(
            ValueError,
            DemonstrationTransitions.synthetic_for_unit_test,
            bad_observations,
            actions,
            rewards,
            next_observations,
            dones,
            seed=31_000_003,
        ),
    )
    check(
        "wrong_observation_shape_rejected",
        expect_raises(
            ValueError,
            DemonstrationTransitions.synthetic_for_unit_test,
            observations[:, :21],
            actions,
            rewards,
            next_observations[:, :21],
            dones,
            seed=31_000_004,
        ),
    )
    bad_dones = dones.copy()
    bad_dones[0] = 0.5
    check(
        "nonbinary_done_rejected",
        expect_raises(
            ValueError,
            DemonstrationTransitions.synthetic_for_unit_test,
            observations,
            actions,
            rewards,
            next_observations,
            bad_dones,
            seed=31_000_005,
        ),
    )
    out_of_bounds = actions.copy()
    out_of_bounds[0, 0] = action_high[0] + 0.1
    bounds_dataset = DemonstrationTransitions.synthetic_for_unit_test(
        observations,
        out_of_bounds,
        rewards,
        next_observations,
        dones,
        seed=31_000_006,
    )
    check(
        "out_of_bounds_action_rejected",
        expect_raises(
            ValueError,
            bounds_dataset.validate_action_bounds,
            action_low,
            action_high,
        ),
    )
    check("candidate_fraction_025_valid", not expect_raises(ValueError, config.validate, hp.batch_size))
    config_050 = QdrSacConfiguration(0.50, 2.5, 100.0)
    check("candidate_fraction_050_valid", not expect_raises(ValueError, config_050.validate, hp.batch_size))
    for label, fraction in [("zero", 0.0), ("one", 1.0), ("nan", float("nan"))]:
        invalid = QdrSacConfiguration(fraction, 2.5, 100.0)
        check(f"invalid_fraction_{label}_rejected", expect_raises(ValueError, invalid.validate, hp.batch_size))
    check("batch_fraction_025_exact", demonstration_batch_size(8, 0.25) == 2)
    check("batch_fraction_050_exact", demonstration_batch_size(8, 0.50) == 4)

    unconfigured = QdrSacAgent(
        observation_mean,
        observation_std,
        action_low,
        action_high,
        hp,
        torch.device("cpu"),
    )
    empty_replay = ReplayBuffer(16, 31_000_007)
    check(
        "unconfigured_update_fails_closed",
        expect_raises(RuntimeError, unconfigured.update, empty_replay),
    )

    agent = QdrSacAgent(
        observation_mean,
        observation_std,
        action_low,
        action_high,
        hp,
        torch.device("cpu"),
    )
    agent.configure_qdr_for_unit_test(
        demonstrations=synthetic,
        seed=31_000_008,
        config=config,
    )
    check("teacher_frozen", not any(parameter.requires_grad for parameter in agent.teacher_actor.parameters()))
    check("teacher_eval", agent.teacher_actor.training is False)
    check("unit_test_mode_flag", agent.unit_test_mode is True)
    teacher_before = state_clone(agent.teacher_actor)
    actor_before_warmstart = state_clone(agent.actor)
    critic_before = state_clone(agent.critic_1)
    warmstart_metrics = agent.critic_warmstart_step(batch_size=8)
    check("warmstart_metrics_finite", all(np.isfinite(value) for value in warmstart_metrics.values()), warmstart_metrics)
    check("warmstart_count_one", agent.critic_warmstart_update_count == 1)
    check("warmstart_changes_critic", not tensors_equal(critic_before, state_clone(agent.critic_1)))
    check("warmstart_does_not_change_actor", tensors_equal(actor_before_warmstart, state_clone(agent.actor)))
    check("warmstart_does_not_change_teacher", tensors_equal(teacher_before, state_clone(agent.teacher_actor)))
    critic_before_evaluation = state_clone(agent.critic_1)
    bellman = agent.demonstration_bellman_loss(synthetic, batch_size=8)
    check("bellman_metrics_finite", all(np.isfinite(value) for value in bellman.values()), bellman)
    check("bellman_evaluation_read_only", tensors_equal(critic_before_evaluation, state_clone(agent.critic_1)))

    replay = ReplayBuffer(64, 31_000_009)
    for index in range(row_count):
        replay.add(
            observations[index] + 0.5,
            actions[index],
            float(rewards[index]),
            next_observations[index] + 0.5,
            bool(dones[index]),
        )
    mixed = agent._mixed_batch(replay)
    check("mixed_batch_size", mixed.size == hp.batch_size)
    check("mixed_demo_rows_exact", int(mixed.demonstration_mask.sum().item()) == 2)
    check("mixed_online_rows_exact", int((~mixed.demonstration_mask).sum().item()) == 6)
    check("mixed_all_finite", all(bool(torch.isfinite(getattr(mixed, key)).all()) for key in ["observations", "actions", "rewards", "next_observations", "dones"]))

    teacher_q = torch.tensor([[2.0], [0.0], [3.0]])
    policy_q = torch.tensor([[1.0], [1.0], [3.0]])
    expected_gate = torch.tensor([[True], [False], [False]])
    check("q_filter_strict_mask", torch.equal(q_filter_mask(teacher_q, policy_q, 0.0, enabled=True), expected_gate))
    check("q_filter_ablation_all_rows", bool(q_filter_mask(teacher_q, policy_q, 0.0, enabled=False).all()))
    check(
        "q_filter_nonfinite_rejected",
        expect_raises(
            ValueError,
            q_filter_mask,
            torch.tensor([[float("nan")]]),
            torch.tensor([[0.0]]),
            0.0,
            enabled=True,
        ),
    )
    policy_actions = torch.zeros((3, 6), requires_grad=True)
    teacher_actions = torch.ones((3, 6))
    behavior_loss, behavior_metrics = q_filtered_behavior_loss(
        policy_actions,
        teacher_actions,
        teacher_q,
        policy_q,
        config=config,
    )
    behavior_loss.backward()
    check("q_filtered_loss_positive", float(behavior_loss.detach().item()) > 0.0)
    check("q_filtered_gate_fraction_one_third", abs(behavior_metrics["q_filter_gate_fraction"] - 1.0 / 3.0) < 1e-7)
    check("q_filtered_loss_has_gradient", policy_actions.grad is not None and bool(torch.isfinite(policy_actions.grad).all()))

    actor_before_update = state_clone(agent.actor)
    update_metrics = agent.update(replay)
    check("qdr_update_metrics_finite", all(np.isfinite(value) for value in update_metrics.values()), update_metrics)
    check("qdr_update_count_one", agent.qdr_update_count == 1)
    check("qdr_actor_updated", not tensors_equal(actor_before_update, state_clone(agent.actor)))
    check("qdr_teacher_still_frozen", tensors_equal(teacher_before, state_clone(agent.teacher_actor)))
    check("qdr_demo_critic_fraction_exact", abs(update_metrics["demonstration_critic_fraction"] - 0.25) < 1e-8)
    check("qdr_anchor_rows_exact", update_metrics["demonstration_anchor_rows"] == 2.0)
    check("qdr_metrics_separate_sac_and_anchor", all(key in update_metrics for key in ["sac_actor_loss", "q_filtered_behavior_loss", "q_filter_gate_fraction", "anchor_coefficient"]))
    check(
        "zero_step_qdr_checkpoint_rejected",
        expect_raises(ValueError, agent.checkpoint_payload, 31_000_008, 0),
    )
    checkpoint = agent.checkpoint_payload(31_000_008, 1)
    check("positive_step_checkpoint_schema", checkpoint["schema"] == "step_31_2_qdr_sac_checkpoint_v1")
    check("checkpoint_records_nonzero_steps", checkpoint["environment_steps"] == 1)
    check("checkpoint_records_teacher", checkpoint["qdr_sac"]["teacher_frozen"] is True and "teacher_actor_state_dict" in checkpoint)
    check("checkpoint_records_shield_authority", checkpoint["qdr_sac"]["traditional_shield_final_authority"] is True)

    ablation_config = QdrSacConfiguration(
        demonstration_fraction=0.25,
        anchor_scale=2.5,
        maximum_anchor_coefficient=100.0,
        use_q_filter=False,
        use_demo_critic_replay=False,
    )
    ablation = QdrSacAgent(
        observation_mean,
        observation_std,
        action_low,
        action_high,
        hp,
        torch.device("cpu"),
    )
    ablation.configure_qdr_for_unit_test(
        demonstrations=synthetic,
        seed=31_000_010,
        config=ablation_config,
    )
    check("no_demo_critic_warmstart_rejected", expect_raises(RuntimeError, ablation.critic_warmstart_step, 8))
    ablation_metrics = ablation.update(replay)
    check("no_demo_critic_fraction_zero", ablation_metrics["demonstration_critic_fraction"] == 0.0)
    check("no_q_filter_all_anchor_rows", ablation_metrics["q_filter_gate_fraction"] == 1.0)

    real_train = load_training_demonstrations(31_000_011)
    check("authorized_train_path_exact", TRAIN_DEMONSTRATIONS.resolve() == (RESULTS / "step_30_2_expert_demonstrations/train.npz").resolve())
    check("authorized_train_hash_exact", real_train.identity_sha256 == TRAIN_SHA256)
    check("authorized_train_rows", real_train.size == 40_634)
    check("authorized_train_provenance", real_train.provenance == "step30_train_allowed_for_step31_training")
    sealed_path = RESULTS / "step_30_2_expert_demonstrations/sealed_lfd_test.npz"
    check(
        "sealed_path_rejected_before_loading",
        expect_raises(
            PermissionError,
            DemonstrationTransitions.from_npz,
            sealed_path,
            expected_path=TRAIN_DEMONSTRATIONS,
            expected_sha256=TRAIN_SHA256,
            provenance="step30_train_allowed_for_step31_training",
            seed=31_000_012,
        ),
    )

    production_normalization_mean = np.asarray(
        normalization["observation_mean"], dtype=np.float32
    )
    production_normalization_std = np.asarray(
        normalization["observation_std"], dtype=np.float32
    )
    production_agent = QdrSacAgent(
        production_normalization_mean,
        production_normalization_std,
        action_low,
        action_high,
        hp,
        torch.device("cpu"),
    )
    production_agent.configure_qdr(
        initializer_path=RESULTS / "step_30_6_lfd_sac_initializers/member_0.pt",
        seed=31_000_013,
        config=config,
    )
    check("production_configuration_not_unit_test", production_agent.unit_test_mode is False)
    check("production_initializer_member_zero", int(production_agent.initializer_payload["member_index"]) == 0)
    check("production_train_hash_recorded", production_agent.demonstrations.identity_sha256 == TRAIN_SHA256)
    check("production_teacher_frozen", not any(parameter.requires_grad for parameter in production_agent.teacher_actor.parameters()))
    check(
        "unauthorized_initializer_rejected",
        expect_raises(
            PermissionError,
            production_agent.configure_qdr,
            initializer_path=RESULTS / "step_30_6_lfd_rehearsal_sac/seed_305000.pt",
            seed=31_000_014,
            config=config,
        ),
    )

    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_31_2_qdr_sac_backend_unit_tests_v1",
        "date": "2026-08-27",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "checks": checks,
        "synthetic_seed_namespace": [31_000_000, 31_099_999],
        "real_data_access": {
            "train_identity_and_production_configuration_only": True,
            "train_gradient_updates": 0,
            "validation_loaded": False,
            "sealed_loaded_or_hashed": False,
        },
        "execution_boundary": {
            "synthetic_optimizer_steps": 3,
            "formal_training_executed": False,
            "tier_a_or_isaac_simulation_executed": False,
            "gui_opened": False,
            "video_created": False,
            "model_checkpoint_written": False,
        },
        "source_hashes": {
            "qdr_backend": digest(ROOT / "steps/step_31_2_qdr_sac.py"),
            "step30_sac_frozen": digest(ROOT / "steps/step_30_5_safe_residual_sac.py"),
            "step30_rehearsal_frozen": digest(ROOT / "steps/step_30_6_demo_rehearsal_sac.py"),
        },
        "next_gate": "user_review_before_step31_3_bounded_training",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_31_2_QDR_BACKEND_TESTS: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
