#!/usr/bin/env python3
"""Build the frozen Step-25.5 remediation protocol."""

from __future__ import annotations

import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "steps/experiments/step_25_5_remediation_protocol.py"

if __name__ == "__main__":
    namespace = runpy.run_path(str(SNAPSHOT))
    raise SystemExit(namespace["main"]())
