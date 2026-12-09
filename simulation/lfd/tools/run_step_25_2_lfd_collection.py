#!/usr/bin/env python3
"""Launch the adopted frozen Step-25.2 data collection implementation."""

from __future__ import annotations

import runpy
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = (
    ROOT / "steps/experiments/step_25_2_lfd_dataset_collection.py"
)


if __name__ == "__main__":
    runpy.run_path(str(SNAPSHOT), run_name="__main__")
