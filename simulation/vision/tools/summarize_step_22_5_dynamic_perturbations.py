#!/usr/bin/env python3
"""Summarize the completed real IsaacSim perturbation cases."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / "results/step_22_5_dynamic_perturbation_summary.json"
payload = json.loads(source.read_text())
cases = payload["cases"]
fields = ["new_lateral_error_mm", "new_axial_error_mm", "new_angle_deg", "min_new_clearance_mm", "max_axial_force_n", "max_grasp_slip_mm"]
stats = {}
for field in fields:
    values = np.asarray([row[field] for row in cases], dtype=float)
    stats[field] = {"mean": round(float(values.mean()), 5), "std": round(float(values.std(ddof=1)), 5), "min": round(float(values.min()), 5), "max": round(float(values.max()), 5)}
result = {"stage": 7, "step": "22.5", "source": str(source.resolve()), "case_count": len(cases), "statistics": stats, "all_success": all(row["result"] == "SUCCESS" for row in cases), "boundary": "Seven camera-position cases and one +2 degree camera-yaw case are a preliminary simulation set; broader camera orientation tolerance and visual closed-loop control remain untested."}
out = ROOT / "results/step_22_5_dynamic_perturbation_statistics.json"
out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
print(f"STEP_22_5_DYNAMIC_STATS: SUCCESS cases={len(cases)} max_lateral_mm={stats['new_lateral_error_mm']['max']:.3f} max_axial_force_n={stats['max_axial_force_n']['max']:.2f}")
print(out)
