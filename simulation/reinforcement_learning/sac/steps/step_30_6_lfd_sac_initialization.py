#!/usr/bin/env python3
"""LfD mean-network transfer helpers for Step-30.6 SAC."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from steps.step_30_3_generalized_lfd import BoundedLfdActor
from steps.step_30_5_safe_residual_sac import SquashedGaussianActor


MEAN_PARAMETER_PREFIXES = ("hidden_1.", "hidden_2.", "mean_head.")


def copy_bounded_lfd_mean(actor: SquashedGaussianActor, source: BoundedLfdActor) -> None:
    """Copy the three deterministic LfD layers into the SAC mean pathway."""

    actor.hidden_1.load_state_dict(source.network[0].state_dict(), strict=True)
    actor.hidden_2.load_state_dict(source.network[2].state_dict(), strict=True)
    actor.mean_head.load_state_dict(source.network[4].state_dict(), strict=True)


def mean_state_dict(actor: SquashedGaussianActor) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in actor.state_dict().items()
        if key.startswith(MEAN_PARAMETER_PREFIXES)
    }


def load_lfd_mean_initializer(
    actor: SquashedGaussianActor, path: str | Path
) -> dict[str, Any]:
    """Load only LfD deterministic layers; preserve SAC log-std and critics."""

    payload: dict[str, Any] = torch.load(Path(path), map_location="cpu", weights_only=True)
    expected_mean = payload["observation_mean"]
    expected_std = payload["observation_std"]
    if not torch.equal(actor.observation_mean.cpu(), expected_mean):
        raise ValueError("LfD initializer observation mean mismatch")
    if not torch.equal(actor.observation_std.cpu(), expected_std):
        raise ValueError("LfD initializer observation std mismatch")
    current = actor.state_dict()
    for key, value in payload["mean_state_dict"].items():
        if not key.startswith(MEAN_PARAMETER_PREFIXES):
            raise ValueError(f"Unexpected initializer tensor: {key}")
        current[key] = value
    actor.load_state_dict(current, strict=True)
    return payload


__all__ = [
    "MEAN_PARAMETER_PREFIXES",
    "copy_bounded_lfd_mean",
    "load_lfd_mean_initializer",
    "mean_state_dict",
]
