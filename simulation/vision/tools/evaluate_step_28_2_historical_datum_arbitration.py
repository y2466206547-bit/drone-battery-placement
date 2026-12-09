#!/usr/bin/env python3
"""Replay the Step-28.2 datum arbitration on frozen Step-27 evidence."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/step_27_3_robustness_formal_raw"
OUTPUT = ROOT / (
    "results/development_archive/step_28_2_safe_datum_candidate_preflight/"
    "historical_step_27_replay.json"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(yz: list[float]) -> float:
    return math.hypot(*yz)


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite historical replay: {OUTPUT}")
    rows: list[dict[str, object]] = []
    for runtime_path in sorted(SOURCE.glob("*/run_001/wrist_empty_bay_runtime.json")):
        runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
        application = runtime["visual_preentry_application"]
        if not application.get("accepted"):
            continue
        datum = runtime["step_24_3_datum_contract"]
        actual = datum["actual_rendered_bay_position_world_m"]
        nominal = datum["controller_nominal_bay_position_world_m"]
        true_yz = [
            (float(actual[index]) - float(nominal[index])) * 1000.0
            for index in (1, 2)
        ]
        empty_yz = [
            float(value)
            for value in application["aggregated_correction_yz_mm"]
        ]
        old_yz = [
            float(value) * 1000.0
            for value in application["old_pack_bay_datum_prior_world_m"][1:]
        ]
        proposed_yz = [old_yz[0], 0.0]
        y_disagreement = abs(empty_yz[0] - old_yz[0])
        empty_z_magnitude = abs(empty_yz[1])
        rows.append(
            {
                "condition_id": runtime_path.parents[1].name,
                "runtime_path": runtime_path.relative_to(ROOT).as_posix(),
                "runtime_sha256": sha256(runtime_path),
                "true_bay_translation_yz_mm": [round(value, 6) for value in true_yz],
                "current_direct_empty_bay_yz_mm": empty_yz,
                "old_pack_datum_yz_mm": old_yz,
                "proposed_effective_yz_mm": proposed_yz,
                "empty_old_y_disagreement_mm": round(y_disagreement, 6),
                "empty_bay_z_magnitude_mm": round(empty_z_magnitude, 6),
                "arbitration_would_accept": (
                    y_disagreement <= 1.25 and empty_z_magnitude <= 1.50
                ),
                "current_direct_true_error_mm": round(
                    norm([empty_yz[i] - true_yz[i] for i in range(2)]), 6
                ),
                "proposed_true_error_mm": round(
                    norm([proposed_yz[i] - true_yz[i] for i in range(2)]), 6
                ),
                "nominal_zero_correction_true_error_mm": round(norm(true_yz), 6),
            }
        )
    current_errors = [float(row["current_direct_true_error_mm"]) for row in rows]
    proposed_errors = [float(row["proposed_true_error_mm"]) for row in rows]
    nominal_errors = [
        float(row["nominal_zero_correction_true_error_mm"]) for row in rows
    ]
    accepted = bool(
        len(rows) == 9
        and all(bool(row["arbitration_would_accept"]) for row in rows)
        and statistics.median(proposed_errors) < statistics.median(current_errors)
        and max(proposed_errors) <= 0.15
    )
    payload = {
        "schema": "step_28_2_historical_datum_arbitration_replay_v1",
        "date": "2026-08-10",
        "scope": (
            "read-only development replay on frozen Step-27 success evidence; "
            "not a fresh confirmation and not a controller execution"
        ),
        "source_root": SOURCE.relative_to(ROOT).as_posix(),
        "run_count": len(rows),
        "rows": rows,
        "summary": {
            "arbitration_accept_count": sum(
                bool(row["arbitration_would_accept"]) for row in rows
            ),
            "current_direct_median_true_error_mm": round(
                statistics.median(current_errors), 6
            ),
            "current_direct_max_true_error_mm": round(max(current_errors), 6),
            "proposed_median_true_error_mm": round(
                statistics.median(proposed_errors), 6
            ),
            "proposed_max_true_error_mm": round(max(proposed_errors), 6),
            "nominal_median_true_error_mm": round(
                statistics.median(nominal_errors), 6
            ),
            "median_improvement_over_current_direct_mm": round(
                statistics.median(current_errors)
                - statistics.median(proposed_errors),
                6,
            ),
        },
        "accepted_for_fresh_confirmation_design": accepted,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"STEP_28_2_HISTORICAL_DATUM_REPLAY: {'PASS' if accepted else 'FAIL'} "
        f"({len(rows)} runs)"
    )
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
