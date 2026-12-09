#!/usr/bin/env python3
"""Exact Step-26.5 geometry model freeze for runtime integration."""

from __future__ import annotations


MODEL_PATH = "results/step_26_5_geometry_behavior_cloning_model.json"
MODEL_SHA256 = "95706e553470058518adf46bd9872e4e55933ec0675ea6021c8c097de9cfa006"
RETAINED_FEATURE_COUNT = 27
NEW_CONFIRMATION_OPENED_AT_FREEZE = False


__all__ = [
    "MODEL_PATH",
    "MODEL_SHA256",
    "RETAINED_FEATURE_COUNT",
    "NEW_CONFIRMATION_OPENED_AT_FREEZE",
]
