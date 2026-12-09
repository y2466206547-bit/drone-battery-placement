#!/usr/bin/env python3
"""QDR-SAC backend for Step31.

This module adds demonstration-transition critic learning, fixed-fraction
demonstration replay, and a conservative twin-Q behavior anchor to the frozen
Step30 SAC interface.  It does not change the environment, action bounds,
reward, or the traditional safety shield.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from steps.step_30_5_safe_residual_sac import ReplayBuffer, SacAgent
from steps.step_30_6_lfd_sac_initialization import load_lfd_mean_initializer


ROOT = Path(__file__).resolve().parents[1]
TRAIN_DEMONSTRATIONS = ROOT / "results/step_30_2_expert_demonstrations/train.npz"
VALIDATION_DEMONSTRATIONS = (
    ROOT / "results/step_30_2_expert_demonstrations/validation.npz"
)
TRAIN_SHA256 = "df28c9f94f49d1e4d127f40caac6bbd2e8c6e78314bb2e9595e13f77905941bf"
VALIDATION_SHA256 = "02727412a5f542c11edc2a33e7dea941ba97f50904bda23ea91547e5a8969ce1"
SYNTHETIC_SEED_MIN = 31_000_000
SYNTHETIC_SEED_MAX = 31_099_999


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class QdrSacConfiguration:
    """Mechanism switches and numeric inputs frozen by the later 31.3 protocol."""

    demonstration_fraction: float
    anchor_scale: float
    maximum_anchor_coefficient: float
    q_filter_margin: float = 0.0
    q_scale_epsilon: float = 1e-6
    use_q_filter: bool = True
    use_demo_critic_replay: bool = True

    def validate(self, batch_size: int) -> None:
        numeric = {
            "demonstration_fraction": self.demonstration_fraction,
            "anchor_scale": self.anchor_scale,
            "maximum_anchor_coefficient": self.maximum_anchor_coefficient,
            "q_filter_margin": self.q_filter_margin,
            "q_scale_epsilon": self.q_scale_epsilon,
        }
        if not all(np.isfinite(value) for value in numeric.values()):
            raise ValueError("QDR-SAC configuration must be finite")
        if not 0.0 < self.demonstration_fraction < 1.0:
            raise ValueError("demonstration_fraction must be strictly between zero and one")
        if self.anchor_scale <= 0.0:
            raise ValueError("anchor_scale must be positive")
        if self.maximum_anchor_coefficient <= 0.0:
            raise ValueError("maximum_anchor_coefficient must be positive")
        if self.q_filter_margin < 0.0:
            raise ValueError("q_filter_margin cannot be negative")
        if self.q_scale_epsilon <= 0.0:
            raise ValueError("q_scale_epsilon must be positive")
        demonstration_rows = demonstration_batch_size(
            batch_size, self.demonstration_fraction
        )
        if demonstration_rows <= 0 or demonstration_rows >= int(batch_size):
            raise ValueError("batch must contain both online and demonstration rows")


@dataclass(frozen=True)
class TransitionBatch:
    observations: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_observations: torch.Tensor
    dones: torch.Tensor
    demonstration_mask: torch.Tensor

    @property
    def size(self) -> int:
        return int(self.observations.shape[0])


class DemonstrationTransitions:
    """Validated immutable full transitions with explicit provenance."""

    REQUIRED_KEYS = (
        "observations",
        "actions",
        "next_observations",
        "rewards",
        "terminated",
        "truncated",
        "episode_seeds",
        "episode_indices",
        "decision_indices",
    )

    def __init__(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_observations: np.ndarray,
        dones: np.ndarray,
        *,
        provenance: str,
        identity_sha256: str | None,
        seed: int,
    ) -> None:
        self.observations = np.asarray(observations, dtype=np.float32).copy()
        self.actions = np.asarray(actions, dtype=np.float32).copy()
        self.rewards = np.asarray(rewards, dtype=np.float32).reshape(-1, 1).copy()
        self.next_observations = np.asarray(
            next_observations, dtype=np.float32
        ).copy()
        self.dones = np.asarray(dones, dtype=np.float32).reshape(-1, 1).copy()
        self.provenance = str(provenance)
        self.identity_sha256 = identity_sha256
        self.rng = np.random.default_rng(int(seed))
        self._validate()

    def _validate(self) -> None:
        row_count = int(self.observations.shape[0])
        if self.observations.ndim != 2 or self.observations.shape[1] != 22:
            raise ValueError("demonstration observations must have shape (N, 22)")
        if self.actions.ndim != 2 or self.actions.shape[1] != 6:
            raise ValueError("demonstration actions must have shape (N, 6)")
        if self.next_observations.shape != self.observations.shape:
            raise ValueError("next_observations must match observations")
        if row_count <= 0:
            raise ValueError("demonstration dataset cannot be empty")
        for name, array in [
            ("actions", self.actions),
            ("rewards", self.rewards),
            ("next_observations", self.next_observations),
            ("dones", self.dones),
        ]:
            if array.shape[0] != row_count:
                raise ValueError(f"{name} row count mismatch")
        for name, array in [
            ("observations", self.observations),
            ("actions", self.actions),
            ("rewards", self.rewards),
            ("next_observations", self.next_observations),
            ("dones", self.dones),
        ]:
            if not np.isfinite(array).all():
                raise ValueError(f"{name} contains non-finite values")
        if not np.isin(self.dones, [0.0, 1.0]).all():
            raise ValueError("dones must be binary")
        for array in [
            self.observations,
            self.actions,
            self.rewards,
            self.next_observations,
            self.dones,
        ]:
            array.setflags(write=False)

    @property
    def size(self) -> int:
        return int(self.observations.shape[0])

    def validate_action_bounds(
        self, action_low: np.ndarray, action_high: np.ndarray
    ) -> None:
        low = np.asarray(action_low, dtype=np.float32).reshape(1, 6)
        high = np.asarray(action_high, dtype=np.float32).reshape(1, 6)
        if not np.all(high > low):
            raise ValueError("action bounds must be strictly ordered")
        tolerance = 1e-6 * np.maximum(1.0, np.abs(high - low))
        if np.any(self.actions < low - tolerance) or np.any(
            self.actions > high + tolerance
        ):
            raise ValueError("demonstration action exceeds frozen action bounds")

    def sample(self, batch_size: int, device: torch.device) -> TransitionBatch:
        if int(batch_size) <= 0:
            raise ValueError("batch_size must be positive")
        indices = self.rng.integers(0, self.size, size=int(batch_size))
        return TransitionBatch(
            observations=torch.as_tensor(self.observations[indices], device=device),
            actions=torch.as_tensor(self.actions[indices], device=device),
            rewards=torch.as_tensor(self.rewards[indices], device=device),
            next_observations=torch.as_tensor(
                self.next_observations[indices], device=device
            ),
            dones=torch.as_tensor(self.dones[indices], device=device),
            demonstration_mask=torch.ones(
                (int(batch_size),), dtype=torch.bool, device=device
            ),
        )

    @classmethod
    def from_npz(
        cls,
        path: Path,
        *,
        expected_path: Path,
        expected_sha256: str,
        provenance: str,
        seed: int,
    ) -> "DemonstrationTransitions":
        resolved = path.resolve()
        if resolved != expected_path.resolve():
            raise PermissionError(
                f"dataset is not authorized for {provenance}: {resolved}"
            )
        identity = sha256(resolved)
        if identity != expected_sha256:
            raise ValueError(f"{provenance} demonstration hash mismatch")
        with np.load(resolved, allow_pickle=False) as data:
            if not all(key in data.files for key in cls.REQUIRED_KEYS):
                raise ValueError("demonstration dataset lacks full transition fields")
            terminated = np.asarray(data["terminated"], dtype=bool)
            truncated = np.asarray(data["truncated"], dtype=bool)
            dones = np.logical_or(terminated, truncated)
            return cls(
                data["observations"],
                data["actions"],
                data["rewards"],
                data["next_observations"],
                dones,
                provenance=provenance,
                identity_sha256=identity,
                seed=seed,
            )

    @classmethod
    def synthetic_for_unit_test(
        cls,
        observations: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_observations: np.ndarray,
        dones: np.ndarray,
        *,
        seed: int,
    ) -> "DemonstrationTransitions":
        if not SYNTHETIC_SEED_MIN <= int(seed) <= SYNTHETIC_SEED_MAX:
            raise PermissionError("synthetic unit-test seed is outside Step31 namespace")
        return cls(
            observations,
            actions,
            rewards,
            next_observations,
            dones,
            provenance="synthetic_unit_test_only",
            identity_sha256=None,
            seed=seed,
        )


def load_training_demonstrations(seed: int) -> DemonstrationTransitions:
    """Load only the Step30 train split authorized by the Step31.1 contract."""

    return DemonstrationTransitions.from_npz(
        TRAIN_DEMONSTRATIONS,
        expected_path=TRAIN_DEMONSTRATIONS,
        expected_sha256=TRAIN_SHA256,
        provenance="step30_train_allowed_for_step31_training",
        seed=seed,
    )


def load_validation_demonstrations(seed: int) -> DemonstrationTransitions:
    """Load the validation split for read-only loss/selection evaluation."""

    return DemonstrationTransitions.from_npz(
        VALIDATION_DEMONSTRATIONS,
        expected_path=VALIDATION_DEMONSTRATIONS,
        expected_sha256=VALIDATION_SHA256,
        provenance="step30_validation_selection_only",
        seed=seed,
    )


def demonstration_batch_size(batch_size: int, fraction: float) -> int:
    if int(batch_size) <= 1:
        raise ValueError("mixed replay batch_size must exceed one")
    if not np.isfinite(fraction) or not 0.0 < float(fraction) < 1.0:
        raise ValueError("demonstration fraction must be strictly between zero and one")
    return int(np.clip(round(int(batch_size) * float(fraction)), 1, int(batch_size) - 1))


def online_transition_batch(
    replay: ReplayBuffer, batch_size: int, device: torch.device
) -> TransitionBatch:
    observations, actions, rewards, next_observations, dones = replay.sample(
        int(batch_size), device
    )
    tensors = [observations, actions, rewards, next_observations, dones]
    if not all(bool(torch.isfinite(tensor).all()) for tensor in tensors):
        raise ValueError("online replay produced non-finite transitions")
    return TransitionBatch(
        observations=observations,
        actions=actions,
        rewards=rewards,
        next_observations=next_observations,
        dones=dones,
        demonstration_mask=torch.zeros(
            (int(batch_size),), dtype=torch.bool, device=device
        ),
    )


def concatenate_and_shuffle_batches(
    online: TransitionBatch,
    demonstrations: TransitionBatch,
    *,
    rng: np.random.Generator,
) -> TransitionBatch:
    if online.observations.device != demonstrations.observations.device:
        raise ValueError("online and demonstration batches must use the same device")
    device = online.observations.device
    permutation = torch.as_tensor(
        rng.permutation(online.size + demonstrations.size),
        dtype=torch.long,
        device=device,
    )

    def merge(name: str) -> torch.Tensor:
        value = torch.cat([getattr(online, name), getattr(demonstrations, name)], dim=0)
        return value[permutation]

    return TransitionBatch(
        observations=merge("observations"),
        actions=merge("actions"),
        rewards=merge("rewards"),
        next_observations=merge("next_observations"),
        dones=merge("dones"),
        demonstration_mask=merge("demonstration_mask"),
    )


def q_filter_mask(
    teacher_q: torch.Tensor,
    policy_q: torch.Tensor,
    margin: float,
    *,
    enabled: bool,
) -> torch.Tensor:
    if teacher_q.shape != policy_q.shape:
        raise ValueError("teacher and policy Q tensors must have equal shapes")
    if not bool(torch.isfinite(teacher_q).all()) or not bool(
        torch.isfinite(policy_q).all()
    ):
        raise ValueError("Q-filter received non-finite values")
    if not enabled:
        return torch.ones_like(teacher_q, dtype=torch.bool)
    return teacher_q > policy_q + float(margin)


def q_filtered_behavior_loss(
    policy_normalized_actions: torch.Tensor,
    teacher_normalized_actions: torch.Tensor,
    teacher_q: torch.Tensor,
    policy_q: torch.Tensor,
    *,
    config: QdrSacConfiguration,
) -> tuple[torch.Tensor, dict[str, float]]:
    if policy_normalized_actions.shape != teacher_normalized_actions.shape:
        raise ValueError("policy and teacher action tensors must have equal shapes")
    if policy_normalized_actions.ndim != 2 or policy_normalized_actions.shape[1] != 6:
        raise ValueError("Q-filter behavior actions must have shape (N, 6)")
    gate = q_filter_mask(
        teacher_q.detach(),
        policy_q.detach(),
        config.q_filter_margin,
        enabled=config.use_q_filter,
    ).reshape(-1)
    row_loss = torch.square(
        policy_normalized_actions - teacher_normalized_actions
    ).mean(dim=1)
    q_scale = policy_q.detach().abs().mean().clamp_min(config.q_scale_epsilon)
    coefficient = torch.clamp(
        torch.as_tensor(
            config.anchor_scale, dtype=q_scale.dtype, device=q_scale.device
        )
        / q_scale,
        max=config.maximum_anchor_coefficient,
    )
    if bool(gate.any()):
        behavior_loss = coefficient * row_loss[gate].mean()
    else:
        behavior_loss = row_loss.sum() * 0.0
    metrics = {
        "q_filter_gate_fraction": float(gate.float().mean().detach().cpu().item()),
        "q_filter_gate_count": float(gate.sum().detach().cpu().item()),
        "anchor_coefficient": float(coefficient.detach().cpu().item()),
        "anchor_unscaled_mse": float(
            (row_loss[gate].mean() if bool(gate.any()) else row_loss.sum() * 0.0)
            .detach()
            .cpu()
            .item()
        ),
    }
    return behavior_loss, metrics


class QdrSacAgent(SacAgent):
    """SAC with full demonstration critic replay and Q-filtered behavior retention."""

    def configure_qdr(
        self,
        *,
        initializer_path: str | Path,
        seed: int,
        config: QdrSacConfiguration,
    ) -> None:
        config.validate(self.hyperparameters.batch_size)
        initializer = Path(initializer_path).resolve()
        allowed_directory = (ROOT / "results/step_30_6_lfd_sac_initializers").resolve()
        if initializer.parent != allowed_directory or initializer.name not in {
            f"member_{index}.pt" for index in range(5)
        }:
            raise PermissionError("initializer is not an authorized Step30.6 LfD member")
        manifest = json.loads((ROOT / "results/step_30_6_manifest.json").read_text())
        frozen = {
            (ROOT / row["path"]).resolve(): row["sha256"]
            for row in manifest["artifacts"]
            if "step_30_6_lfd_sac_initializers/member_" in row["path"]
        }
        if initializer not in frozen or sha256(initializer) != frozen[initializer]:
            raise ValueError("LfD initializer identity does not match Step30.6 freeze")
        self.initializer_payload = load_lfd_mean_initializer(self.actor, initializer)
        demonstrations = load_training_demonstrations(int(seed) + 31)
        self._finish_qdr_configuration(
            demonstrations=demonstrations,
            config=config,
            seed=seed,
            initializer_path=str(initializer.relative_to(ROOT)),
            initializer_sha256=frozen[initializer],
            unit_test_mode=False,
        )

    def configure_qdr_for_unit_test(
        self,
        *,
        demonstrations: DemonstrationTransitions,
        seed: int,
        config: QdrSacConfiguration,
    ) -> None:
        if demonstrations.provenance != "synthetic_unit_test_only":
            raise PermissionError("unit-test configuration requires synthetic provenance")
        if not SYNTHETIC_SEED_MIN <= int(seed) <= SYNTHETIC_SEED_MAX:
            raise PermissionError("unit-test agent seed is outside Step31 namespace")
        config.validate(self.hyperparameters.batch_size)
        self.initializer_payload = {"member_index": -1, "synthetic": True}
        self._finish_qdr_configuration(
            demonstrations=demonstrations,
            config=config,
            seed=seed,
            initializer_path="synthetic_unit_test_only",
            initializer_sha256=None,
            unit_test_mode=True,
        )

    def _finish_qdr_configuration(
        self,
        *,
        demonstrations: DemonstrationTransitions,
        config: QdrSacConfiguration,
        seed: int,
        initializer_path: str,
        initializer_sha256: str | None,
        unit_test_mode: bool,
    ) -> None:
        demonstrations.validate_action_bounds(
            self.action_low.detach().cpu().numpy(),
            self.action_high.detach().cpu().numpy(),
        )
        self.qdr_config = config
        self.demonstrations = demonstrations
        self.qdr_rng = np.random.default_rng(int(seed) + 97)
        self.teacher_actor = copy.deepcopy(self.actor).to(self.device)
        self.teacher_actor.eval()
        self.teacher_actor.requires_grad_(False)
        self.initializer_path = initializer_path
        self.initializer_sha256 = initializer_sha256
        self.unit_test_mode = bool(unit_test_mode)
        self.critic_warmstart_update_count = 0
        self.qdr_update_count = 0

    def _require_configured(self) -> None:
        if not hasattr(self, "qdr_config") or not hasattr(self, "teacher_actor"):
            raise RuntimeError("QDR-SAC must be configured before use")

    def _mixed_batch(self, replay: ReplayBuffer) -> TransitionBatch:
        self._require_configured()
        batch_size = self.hyperparameters.batch_size
        demo_rows = demonstration_batch_size(
            batch_size, self.qdr_config.demonstration_fraction
        )
        online_rows = batch_size - demo_rows
        online = online_transition_batch(replay, online_rows, self.device)
        demonstrations = self.demonstrations.sample(demo_rows, self.device)
        return concatenate_and_shuffle_batches(
            online, demonstrations, rng=self.qdr_rng
        )

    def _critic_target(self, batch: TransitionBatch) -> torch.Tensor:
        hp = self.hyperparameters
        with torch.no_grad():
            _, next_action, next_log_probability = self.actor.sample(
                batch.next_observations
            )
            next_q = torch.minimum(
                self.target_critic_1(batch.next_observations, next_action),
                self.target_critic_2(batch.next_observations, next_action),
            ) - self.alpha.detach() * next_log_probability
            return batch.rewards + hp.discount * (1.0 - batch.dones) * next_q

    def _update_critics(
        self, batch: TransitionBatch, target_q: torch.Tensor
    ) -> torch.Tensor:
        normalized_action = self.normalize_action(batch.actions)
        q_1 = self.critic_1(batch.observations, normalized_action)
        q_2 = self.critic_2(batch.observations, normalized_action)
        critic_loss = F.mse_loss(q_1, target_q) + F.mse_loss(q_2, target_q)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(
            [*self.critic_1.parameters(), *self.critic_2.parameters()],
            self.hyperparameters.gradient_norm_clip,
        )
        self.critic_optimizer.step()
        return critic_loss

    def _polyak_update(self) -> None:
        with torch.no_grad():
            for target, source in (
                (self.target_critic_1, self.critic_1),
                (self.target_critic_2, self.critic_2),
            ):
                for target_parameter, parameter in zip(
                    target.parameters(), source.parameters()
                ):
                    target_parameter.mul_(
                        1.0 - self.hyperparameters.tau
                    ).add_(parameter, alpha=self.hyperparameters.tau)

    def critic_warmstart_step(self, batch_size: int | None = None) -> dict[str, float]:
        """Perform one demo-only critic update with deterministic teacher targets."""

        self._require_configured()
        if not self.qdr_config.use_demo_critic_replay:
            raise RuntimeError("critic warm-start is disabled by this ablation")
        rows = int(batch_size or self.hyperparameters.batch_size)
        batch = self.demonstrations.sample(rows, self.device)
        with torch.no_grad():
            teacher_next_action = self.teacher_actor.deterministic(
                batch.next_observations
            )
            teacher_next_normalized = self.normalize_action(teacher_next_action)
            next_q = torch.minimum(
                self.target_critic_1(
                    batch.next_observations, teacher_next_normalized
                ),
                self.target_critic_2(
                    batch.next_observations, teacher_next_normalized
                ),
            )
            target_q = batch.rewards + self.hyperparameters.discount * (
                1.0 - batch.dones
            ) * next_q
        critic_loss = self._update_critics(batch, target_q)
        self._polyak_update()
        self.critic_warmstart_update_count += 1
        return {
            "critic_warmstart_loss": float(critic_loss.detach().cpu().item()),
            "critic_warmstart_mean_target_q": float(
                target_q.detach().mean().cpu().item()
            ),
            "critic_warmstart_updates": float(self.critic_warmstart_update_count),
        }

    @torch.no_grad()
    def demonstration_bellman_loss(
        self, demonstrations: DemonstrationTransitions, batch_size: int
    ) -> dict[str, float]:
        """Read-only teacher-target critic loss for train/validation selection."""

        self._require_configured()
        if demonstrations.provenance not in {
            "step30_train_allowed_for_step31_training",
            "step30_validation_selection_only",
            "synthetic_unit_test_only",
        }:
            raise PermissionError("demonstration provenance is not authorized")
        batch = demonstrations.sample(int(batch_size), self.device)
        teacher_next_action = self.teacher_actor.deterministic(batch.next_observations)
        teacher_next_normalized = self.normalize_action(teacher_next_action)
        target_q = batch.rewards + self.hyperparameters.discount * (
            1.0 - batch.dones
        ) * torch.minimum(
            self.target_critic_1(batch.next_observations, teacher_next_normalized),
            self.target_critic_2(batch.next_observations, teacher_next_normalized),
        )
        normalized_action = self.normalize_action(batch.actions)
        loss_1 = F.mse_loss(
            self.critic_1(batch.observations, normalized_action), target_q
        )
        loss_2 = F.mse_loss(
            self.critic_2(batch.observations, normalized_action), target_q
        )
        return {
            "critic_1_bellman_loss": float(loss_1.cpu().item()),
            "critic_2_bellman_loss": float(loss_2.cpu().item()),
            "mean_bellman_loss": float((0.5 * (loss_1 + loss_2)).cpu().item()),
        }

    def update(self, replay: ReplayBuffer) -> dict[str, float]:
        self._require_configured()
        hp = self.hyperparameters
        if self.qdr_config.use_demo_critic_replay:
            batch = self._mixed_batch(replay)
            demo_batch = TransitionBatch(
                observations=batch.observations[batch.demonstration_mask],
                actions=batch.actions[batch.demonstration_mask],
                rewards=batch.rewards[batch.demonstration_mask],
                next_observations=batch.next_observations[batch.demonstration_mask],
                dones=batch.dones[batch.demonstration_mask],
                demonstration_mask=torch.ones(
                    int(batch.demonstration_mask.sum().item()),
                    dtype=torch.bool,
                    device=self.device,
                ),
            )
        else:
            batch = online_transition_batch(replay, hp.batch_size, self.device)
            demo_rows = demonstration_batch_size(
                hp.batch_size, self.qdr_config.demonstration_fraction
            )
            demo_batch = self.demonstrations.sample(demo_rows, self.device)

        target_q = self._critic_target(batch)
        critic_loss = self._update_critics(batch, target_q)

        _, policy_action, log_probability = self.actor.sample(batch.observations)
        policy_q = torch.minimum(
            self.critic_1(batch.observations, policy_action),
            self.critic_2(batch.observations, policy_action),
        )
        sac_actor_loss = (
            self.alpha.detach() * log_probability - policy_q
        ).mean()

        teacher_physical = self.teacher_actor.deterministic(demo_batch.observations)
        teacher_normalized = self.normalize_action(teacher_physical)
        current_mean, _ = self.actor.distribution_parameters(demo_batch.observations)
        current_normalized = torch.tanh(current_mean)
        with torch.no_grad():
            teacher_q = torch.minimum(
                self.critic_1(demo_batch.observations, teacher_normalized),
                self.critic_2(demo_batch.observations, teacher_normalized),
            )
            current_q = torch.minimum(
                self.critic_1(demo_batch.observations, current_normalized.detach()),
                self.critic_2(demo_batch.observations, current_normalized.detach()),
            )
        behavior_loss, behavior_metrics = q_filtered_behavior_loss(
            current_normalized,
            teacher_normalized.detach(),
            teacher_q,
            current_q,
            config=self.qdr_config,
        )
        actor_loss = sac_actor_loss + behavior_loss
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), hp.gradient_norm_clip)
        self.actor_optimizer.step()

        alpha_loss = -(
            self.log_alpha * (log_probability.detach() + hp.target_entropy)
        ).mean()
        self.alpha_optimizer.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_optimizer.step()
        self._polyak_update()
        self.update_count += 1
        self.qdr_update_count += 1

        metrics = {
            "critic_loss": float(critic_loss.detach().cpu().item()),
            "actor_loss": float(actor_loss.detach().cpu().item()),
            "sac_actor_loss": float(sac_actor_loss.detach().cpu().item()),
            "q_filtered_behavior_loss": float(behavior_loss.detach().cpu().item()),
            "alpha_loss": float(alpha_loss.detach().cpu().item()),
            "alpha": float(self.alpha.detach().cpu().item()),
            "mean_target_q": float(target_q.detach().mean().cpu().item()),
            "demonstration_critic_fraction": float(
                batch.demonstration_mask.float().mean().detach().cpu().item()
            ),
            "demonstration_anchor_rows": float(demo_batch.size),
        }
        metrics.update(behavior_metrics)
        if not all(np.isfinite(value) for value in metrics.values()):
            raise FloatingPointError("QDR-SAC update produced non-finite metrics")
        return metrics

    def checkpoint_payload(self, seed: int, environment_steps: int) -> dict[str, Any]:
        self._require_configured()
        if int(environment_steps) <= 0:
            raise ValueError("QDR-SAC checkpoint must contain nonzero RL experience")
        payload = super().checkpoint_payload(seed, environment_steps)
        payload["schema"] = "step_31_2_qdr_sac_checkpoint_v1"
        payload["qdr_sac"] = {
            "configuration": asdict(self.qdr_config),
            "initializer_path": self.initializer_path,
            "initializer_sha256": self.initializer_sha256,
            "initializer_member_index": int(self.initializer_payload["member_index"]),
            "demonstration_provenance": self.demonstrations.provenance,
            "demonstration_sha256": self.demonstrations.identity_sha256,
            "critic_warmstart_update_count": int(
                self.critic_warmstart_update_count
            ),
            "qdr_update_count": int(self.qdr_update_count),
            "teacher_frozen": True,
            "traditional_shield_final_authority": True,
            "unit_test_mode": self.unit_test_mode,
        }
        payload["teacher_actor_state_dict"] = {
            key: value.detach().cpu().clone()
            for key, value in self.teacher_actor.state_dict().items()
        }
        return payload


__all__ = [
    "DemonstrationTransitions",
    "QdrSacAgent",
    "QdrSacConfiguration",
    "TransitionBatch",
    "concatenate_and_shuffle_batches",
    "demonstration_batch_size",
    "load_training_demonstrations",
    "load_validation_demonstrations",
    "online_transition_batch",
    "q_filter_mask",
    "q_filtered_behavior_loss",
]
