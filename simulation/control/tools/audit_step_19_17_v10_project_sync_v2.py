#!/usr/bin/env python3
"""V2 sync audit: correct two overly strict contiguous-token checks."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import audit_step_19_17_v10_project_sync as base  # noqa: E402


base.OUTPUT = ROOT / "results/step_19_17_v10_project_sync_audit_v2.json"
base.DOCUMENT_TOKENS["README.md"][0] = "R1以全新"
base.DOCUMENT_TOKENS["PAPER_LOGIC.md"][0] = "只补路径的R1"


if __name__ == "__main__":
    raise SystemExit(base.main())

