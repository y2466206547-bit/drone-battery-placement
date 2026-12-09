#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "results/step_22_5_empty_bay_observation_baseline"
S = ROOT / "results/step_22_4_rear_empty_bay_observation"
mask = np.asarray(Image.open(D / "empty_bay_aperture_prediction_mask.png"), dtype=bool)
depth = np.asarray(Image.open(S / "empty_bay_observation_depth_mm.png"), dtype=float)
gy, gx = np.gradient(depth)
gradient = np.hypot(gx, gy)
ys, xs = np.where(mask)
x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
rows = []
for x in range(x0, x1 + 1):
    r = np.flatnonzero(mask[:, x])
    if len(r):
        rows.extend([["top", int(x), int(r.min()), float(gradient[r.min(), x])], ["bottom", int(x), int(r.max()), float(gradient[r.max(), x])]])
for y in range(y0, y1 + 1):
    c = np.flatnonzero(mask[y])
    if len(c):
        rows.extend([["left", int(c.min()), int(y), float(gradient[y, c.min()])], ["right", int(c.max()), int(y), float(gradient[y, c.max()])]])
values = np.asarray([r[3] for r in rows])
threshold = float(np.percentile(values, 85))
selected = [r for r in rows if r[3] >= threshold]
out = {"stage": 7, "step": "22.5", "ground_truth_accessed": False, "method": "RGB-D boundary depth-gradient candidates", "candidate_count": len(rows), "selected_count": len(selected), "gradient_threshold": threshold, "all_candidates": rows, "selected_candidates": selected, "boundary": "Selected depth edges are inputs to subsequent line grouping; no 3D control claim."}
path = D / "step_22_5_depth_edge_candidates.json"
path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
print(f"STEP_22_5_DEPTH_EDGES: SUCCESS candidates={len(rows)} selected={len(selected)} threshold={threshold:.1f}")
print(path)
