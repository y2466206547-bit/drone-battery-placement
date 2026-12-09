#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; D=ROOT/"results/step_22_5_empty_bay_observation_baseline"
data=json.loads((D/"step_22_5_depth_edge_candidates.json").read_text())
rows=data["all_candidates"]
values=np.asarray([r[3] for r in rows]); best=None
for percentile in range(50,91,5):
    th=float(np.percentile(values,percentile)); chosen=[r for r in rows if r[3]>=th]; counts={n:sum(r[0]==n for r in chosen) for n in ("top","bottom","left","right")}; score=sum(min(counts[n],8) for n in counts)
    if best is None or score>best[0]: best=(score,percentile,th,counts)
score,percentile,th,counts=best
out={"stage":7,"step":"22.5","ground_truth_accessed":False,"method":"adaptive depth-gradient edge threshold","selected_percentile":percentile,"threshold":th,"line_candidate_counts":counts,"four_edge_groups_available":all(v>=2 for v in counts.values()),"boundary":"Adaptive threshold selection precedes continuity-constrained line fitting."}
path=D/"step_22_5_adaptive_depth_edge_selection.json"; path.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")
print(f"STEP_22_5_ADAPTIVE_EDGES: SUCCESS percentile={percentile} counts={counts}"); print(path)
