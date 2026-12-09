#!/usr/bin/env python3
"""Launch the frozen Step-25.5 boundary collection implementation."""

from __future__ import annotations

import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "steps/experiments/step_25_5_boundary_collection.py"

if __name__ == "__main__":
    runpy.run_path(str(SNAPSHOT), run_name="__main__")
