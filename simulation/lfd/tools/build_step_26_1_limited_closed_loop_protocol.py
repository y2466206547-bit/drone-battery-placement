#!/usr/bin/env python3
"""Build the deterministic Step-26.1 limited-control protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from steps.experiments.step_26_1_limited_closed_loop_protocol import build_protocol


OUTPUT = ROOT / "results/step_26_1_limited_closed_loop_protocol.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    protocol = build_protocol()
    protocol["immutable_inputs"]["step_25_5_confirmatory_evaluation_sha256"] = sha256(
        ROOT / "results/step_25_5_confirmatory_evaluation.json"
    )
    protocol["immutable_inputs"]["old_step_25_4_evaluation_sha256"] = sha256(
        ROOT / "results/step_25_4_sealed_evaluation.json"
    )
    OUTPUT.write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_26_1_PROTOCOL_BUILD: PASS "
        "(one YZ event, analytical supervisor, four paired pilot conditions)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
