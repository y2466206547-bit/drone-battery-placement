#!/usr/bin/env python3
"""Evaluate the Step 22.5 detector under small synthetic RGB-D perturbations."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT_DIR / "results/step_22_4_rear_empty_bay_observation"
OUTPUT_DIR = PROJECT_DIR / "results/step_22_5_empty_bay_observation_baseline"
BASELINE = PROJECT_DIR / "tools/run_step_22_5_empty_bay_observation_baseline.py"


def shift_array(array: np.ndarray, dx: int, dy: int, fill: int = 0) -> np.ndarray:
    out = np.full_like(array, fill)
    h, w = array.shape[:2]
    sx0, sx1 = max(0, -dx), min(w, w - dx)
    sy0, sy1 = max(0, -dy), min(h, h - dy)
    dx0, dx1 = max(0, dx), min(w, w + dx)
    dy0, dy1 = max(0, dy), min(h, h + dy)
    out[dy0:dy1, dx0:dx1] = array[sy0:sy1, sx0:sx1]
    return out


def main() -> int:
    rgb = np.asarray(Image.open(SOURCE_DIR / "empty_bay_observation_rgb.png").convert("RGB"))
    depth = np.asarray(Image.open(SOURCE_DIR / "empty_bay_observation_depth_mm.png"), dtype=np.uint16)
    nominal = np.asarray([311.0, 250.0])
    cases = [("nominal", 0, 0, 0), ("left4", -4, 0, 0), ("right4", 4, 0, 0),
             ("up4", 0, -4, 0), ("down4", 0, 4, 0), ("depth_plus10", 0, 0, 10),
             ("depth_minus10", 0, 0, -10)]
    rows = []
    with tempfile.TemporaryDirectory(prefix="step_22_5_perturb_") as temp:
        temp_path = Path(temp)
        for name, dx, dy, dz in cases:
            case = temp_path / name
            case.mkdir()
            Image.fromarray(shift_array(rgb, dx, dy, 0)).save(case / "rgb.png")
            shifted_depth = shift_array(depth, dx, dy, 0).astype(np.int32) + dz
            Image.fromarray(np.clip(shifted_depth, 0, 65535).astype(np.uint16)).save(case / "depth.png")
            out = case / "out"
            result = subprocess.run(["python3", str(BASELINE), "--rgb", str(case / "rgb.png"),
                                     "--depth", str(case / "depth.png"), "--output-dir", str(out)],
                                    check=True, capture_output=True, text=True)
            payload = json.loads((out / "step_22_5_empty_bay_prediction.json").read_text())
            predicted = np.asarray(payload["prediction"]["entrance_rim_center_uv"], dtype=float)
            expected = nominal + np.asarray([dx, dy], dtype=float)
            rows.append({"case": name, "expected_uv": expected.tolist(), "predicted_uv": predicted.tolist(),
                         "error_px": round(float(np.linalg.norm(predicted - expected)), 4),
                         "depth_m": payload["prediction"]["median_depth_m"]})
    errors = np.asarray([row["error_px"] for row in rows])
    output = {"stage": 7, "step": "22.5", "ground_truth_accessed": False,
              "method": "synthetic small RGB-D perturbation repeatability",
              "cases": rows, "summary": {"case_count": len(rows), "mean_error_px": round(float(errors.mean()), 4),
              "max_error_px": round(float(errors.max()), 4), "all_within_10px": bool(np.all(errors <= 10.0))},
              "boundary": "Synthetic sensor perturbations are not a substitute for rerendered camera/target poses; 3D/6D estimation and control remain unproven."}
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / "step_22_5_perturbation_repeatability.json"
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_22_5_PERTURBATION: {'SUCCESS' if output['summary']['all_within_10px'] else 'FAILED'} "
          f"cases={len(rows)} mean_error_px={errors.mean():.3f} max_error_px={errors.max():.3f}")
    print(path)
    return 0 if output["summary"]["all_within_10px"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
